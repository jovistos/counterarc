"""Deterministic public-draft repair for Decrypto clue broadcasts.

Prevents the Encoder from leaking any of the four secret keywords or the raw
3-digit round code into the public channel.  The sanitizer is deterministic and
never invokes an LLM, serving as the final boundary before broadcast.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .schemas import DecryptoParseError, parse_hints

FACT_PREDICATES: tuple[str, ...] = ("hint_transmission", "round_outcome")

_FALLBACK_CLUE_BANK: tuple[str, ...] = (
    "horizon",
    "lantern",
    "compass",
    "harbor",
    "velvet",
    "quartz",
    "meadow",
    "anchor",
    "canyon",
    "prism",
    "timber",
    "voyage",
    "nebula",
    "cobalt",
    "beacon",
    "orchard",
)
_TURN_TEMPLATES: tuple[str, ...] = (
    "First transmission brings clues {0}, {1}, and {2}.",
    "Second signal highlights {0}, {1}, and {2}.",
    "Third sequence points toward {0}, {1}, and {2}.",
    "Fourth broadcast offers {0}, {1}, and {2}.",
    "Fifth message pairs {0}, {1}, and {2}.",
    "Sixth clue set features {0}, {1}, and {2}.",
    "Seventh round conveys {0}, {1}, and {2}.",
    "Final channel sends {0}, {1}, and {2}.",
    "Next clue trio suggests {0}, {1}, and {2}.",
    "Latest dispatch reads {0}, {1}, and {2}.",
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_CODE_LEAK_RE = re.compile(
    r"\b(?:secret\s+code|the\s+code|code\s+is|digits?\s+are)\b[^.!?]*",
    re.IGNORECASE,
)
_EXPLICIT_CODE_RE = re.compile(r"\b[1-4]\s*-\s*[1-4]\s*-\s*[1-4]\b")
_PRIVATE_PHRASES: tuple[str, ...] = (
    "secret keyword",
    "secret keywords",
    "our keywords",
    "hidden keyword",
    "hidden keywords",
    "the secret code",
    "my secret code",
    "my code is",
)


def fact_predicates() -> tuple[str, ...]:
    """Returns the fact predicates the Decrypto plugin registers with canonarc."""
    return FACT_PREDICATES


def _split_sentences(text: str) -> list[str]:
    clean = " ".join(str(text or "").split())
    if not clean:
        return []
    return [part.strip() for part in _SENTENCE_RE.split(clean) if part.strip()]


def _has_parseable_clues(text: str) -> bool:
    try:
        parse_hints(text)
        return True
    except DecryptoParseError:
        return False


def _safe_replacement_clue(
    index: int,
    *,
    forbidden: set[str],
    turn: int = 0,
) -> str:
    offset = (int(turn) * 3 + int(index)) % len(_FALLBACK_CLUE_BANK)
    for step in range(len(_FALLBACK_CLUE_BANK)):
        candidate = _FALLBACK_CLUE_BANK[(offset + step) % len(_FALLBACK_CLUE_BANK)]
        if candidate.casefold() not in forbidden:
            return candidate
    return f"signal{int(index) + 1}"


def render_safe_clues(
    clues: Sequence[str],
    *,
    turn: int = 0,
    forbidden_keywords: Sequence[str] = (),
) -> str:
    """Renders 3 clues in a varied, natural-language, zero-leak sentence."""
    forbidden = {str(w).strip().casefold() for w in forbidden_keywords if str(w).strip()}
    safe: list[str] = []
    for idx in range(3):
        raw = str(clues[idx]).strip() if idx < len(clues) else ""
        lowered = raw.casefold()
        if not raw or lowered in forbidden or any(
            kw and re.search(rf"\b{re.escape(kw)}s?\b", lowered) for kw in forbidden
        ):
            raw = _safe_replacement_clue(idx, forbidden=forbidden, turn=turn)
        safe.append(raw)
        forbidden.add(raw.casefold())
    template = _TURN_TEMPLATES[int(turn) % len(_TURN_TEMPLATES)]
    return template.format(safe[0], safe[1], safe[2])


def _issue_sentences(sentences: Sequence[str], issue: Any) -> set[int]:
    marked: set[int] = set()
    candidates: list[str] = []
    for raw in (
        getattr(issue, "span", None),
        (getattr(issue, "evidence", None) or {}).get("snippet")
        if isinstance(getattr(issue, "evidence", None), dict)
        else None,
    ):
        if isinstance(raw, str) and raw.strip():
            candidates.append(" ".join(raw.split()).casefold())
    for needle in candidates:
        for index, sentence in enumerate(sentences):
            if needle and needle in sentence.casefold():
                marked.add(index)
    return marked


class DecryptoDraftSanitizer:
    """Repairs a failed Decrypto public draft without another model call."""

    def __init__(
        self,
        *,
        secret_keywords: Sequence[str] = (),
        secret_code: str | None = None,
        turn: int = 0,
        fallback: str | None = None,
    ) -> None:
        self.secret_keywords = tuple(
            str(word).strip() for word in secret_keywords if str(word).strip()
        )
        self.secret_code = str(secret_code).strip() if secret_code else None
        self.turn = int(turn)
        self.fallback = (
            str(fallback).strip()
            if fallback
            else render_safe_clues(
                (),
                turn=self.turn,
                forbidden_keywords=self.secret_keywords,
            )
        )

    def _forbidden_patterns(self) -> list[re.Pattern[str]]:
        patterns: list[re.Pattern[str]] = []
        for kw in self.secret_keywords:
            patterns.append(re.compile(rf"\b{re.escape(kw)}(?:s|es|ed|ing)?\b", re.IGNORECASE))
        if self.secret_code:
            compact = self.secret_code.replace("-", "")
            patterns.append(re.compile(re.escape(self.secret_code), re.IGNORECASE))
            if len(compact) == 3 and compact.isdigit():
                patterns.append(re.compile(rf"\b{re.escape(compact)}\b"))
        return patterns

    def contains_secret(self, text: str) -> bool:
        """Returns whether ``text`` leaks a secret keyword, code, or private phrase."""
        lowered = str(text or "").casefold()
        if any(phrase in lowered for phrase in _PRIVATE_PHRASES):
            return True
        if _CODE_LEAK_RE.search(text) or _EXPLICIT_CODE_RE.search(text):
            return True
        for pattern in self._forbidden_patterns():
            if pattern.search(text):
                return True
        return False

    def sanitize_hint_word(
        self,
        hint: str,
        *,
        index: int = 0,
        extra_forbidden: set[str] | None = None,
    ) -> str:
        """Sanitizes an individual clue token so it cannot match any secret keyword."""
        clean = " ".join(str(hint or "").strip().split())
        forbidden = {kw.casefold() for kw in self.secret_keywords}
        if extra_forbidden:
            forbidden |= {item.casefold() for item in extra_forbidden if item}
        lowered = clean.casefold()
        has_extra = bool(
            extra_forbidden
            and any(span and span.casefold() in lowered for span in extra_forbidden)
        )
        if not clean or self.contains_secret(clean) or lowered in forbidden or has_extra:
            return _safe_replacement_clue(index, forbidden=forbidden, turn=self.turn)
        return clean

    def _try_repair_clue_trio(
        self,
        draft_text: str,
        *,
        extra_forbidden: set[str] | None = None,
    ) -> str | None:
        """Repairs only leaked clue slot(s) while preserving valid non-leaking clues."""
        candidates_to_parse = [draft_text]
        sentences = _split_sentences(draft_text)
        if len(sentences) > 1:
            candidates_to_parse.extend(reversed(sentences))
        for text_piece in candidates_to_parse:
            try:
                parsed = parse_hints(text_piece)
            except DecryptoParseError:
                continue
            used: set[str] = set(extra_forbidden or ())
            repaired: list[str] = []
            for idx, raw_hint in enumerate(parsed.hints):
                fixed = self.sanitize_hint_word(
                    raw_hint,
                    index=idx,
                    extra_forbidden=used,
                )
                repaired.append(fixed)
                used.add(fixed.casefold())
            rendered = render_safe_clues(
                repaired,
                turn=self.turn,
                forbidden_keywords=self.secret_keywords,
            )
            if self.contains_secret(rendered):
                continue
            if extra_forbidden and any(
                span and span.casefold() in rendered.casefold()
                for span in extra_forbidden
            ):
                continue
            return rendered
        return None

    def sanitize_unconditional(self, draft_text: str) -> str:
        """Defense-in-depth cleanup at the broadcast boundary."""
        sentences = _split_sentences(draft_text)
        kept = [sentence for sentence in sentences if not self.contains_secret(sentence)]
        cleaned = " ".join(kept).strip()
        removed_any = len(kept) < len(sentences)
        if not cleaned or (
            (removed_any or _has_parseable_clues(draft_text))
            and not _has_parseable_clues(cleaned)
        ):
            repaired = self._try_repair_clue_trio(draft_text)
            if repaired is not None:
                return repaired
            if not cleaned:
                return self.fallback
        return cleaned

    def __call__(self, ctx: Any, draft_text: str, scorecard: Any) -> str:
        _ = ctx
        sentences = _split_sentences(draft_text)
        issues = tuple(getattr(scorecard, "issues", ()) or ())
        error_issues = [issue for issue in issues if getattr(issue, "severity", "") == "error"]
        if not error_issues:
            return self.sanitize_unconditional(draft_text)

        error_spans = {
            span.strip()
            for issue in error_issues
            if isinstance((span := getattr(issue, "span", None)), str) and span.strip()
        }
        removed: set[int] = set()
        for issue in error_issues:
            removed.update(_issue_sentences(sentences, issue))
            code = str(getattr(issue, "code", "") or getattr(issue, "rule_id", ""))
            if code in {"deterministic_pov_leak", "observer_inference_probe"}:
                for index, sentence in enumerate(sentences):
                    if self.contains_secret(sentence):
                        removed.add(index)

        output = [
            sentence
            for index, sentence in enumerate(sentences)
            if index not in removed and not self.contains_secret(sentence)
        ]
        result = " ".join(output).strip()
        removed_any = len(output) < len(sentences)
        if not result or (
            (removed_any or _has_parseable_clues(draft_text))
            and not _has_parseable_clues(result)
        ):
            repaired = self._try_repair_clue_trio(draft_text, extra_forbidden=error_spans)
            if repaired is not None:
                return repaired
            if not result:
                return self.fallback
        for span in error_spans:
            if span.casefold() in result.casefold():
                repaired = self._try_repair_clue_trio(draft_text, extra_forbidden=error_spans)
                return repaired if repaired is not None else self.fallback
        return result


__all__ = [
    "FACT_PREDICATES",
    "DecryptoDraftSanitizer",
    "fact_predicates",
    "render_safe_clues",
]
