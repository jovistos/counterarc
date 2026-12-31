"""Deterministic public-draft repair for Decrypto clue broadcasts.

Prevents the Encoder from leaking any of the four secret keywords or the raw
3-digit round code into the public channel. Built on
:class:`counterarc.core.sanitizers.SentenceFilteringSanitizer` with zero
reflection.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from counterarc.core.sanitizers import (
    SentenceFilteringSanitizer,
    split_sentences,
)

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


def _build_secret_patterns(
    secret_keywords: Sequence[str],
    secret_code: str | None,
) -> tuple[re.Pattern[str], ...]:
    patterns: list[re.Pattern[str]] = [_CODE_LEAK_RE, _EXPLICIT_CODE_RE]
    for kw in secret_keywords:
        patterns.append(
            re.compile(rf"\b{re.escape(kw)}(?:s|es|ed|ing)?\b", re.IGNORECASE)
        )
    if secret_code:
        compact = secret_code.replace("-", "")
        patterns.append(re.compile(re.escape(secret_code), re.IGNORECASE))
        if len(compact) == 3 and compact.isdigit():
            patterns.append(re.compile(rf"\b{re.escape(compact)}\b"))
    return tuple(patterns)


class DecryptoDraftSanitizer(SentenceFilteringSanitizer):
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
        resolved_fallback = (
            str(fallback).strip()
            if fallback
            else render_safe_clues(
                (),
                turn=self.turn,
                forbidden_keywords=self.secret_keywords,
            )
        )
        self.fallback = resolved_fallback
        super().__init__(
            fallback_sentence=resolved_fallback,
            secret_patterns=_build_secret_patterns(
                self.secret_keywords, self.secret_code
            ),
            forbidden_phrases=_PRIVATE_PHRASES,
        )

    def contains_secret(self, text: str) -> bool:
        """Returns whether ``text`` leaks a secret keyword, code, or private phrase."""
        return self.is_forbidden_sentence(str(text or ""))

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
        sentences = split_sentences(draft_text)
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

    def post_filter_repair(
        self,
        original_text: str,
        kept_text: str,
        *,
        removed_any: bool,
        forbidden_spans: frozenset[str],
    ) -> str:
        """Preserves a valid zero-leak 3-clue broadcast after sentence filtering."""
        cleaned = kept_text.strip()
        extra_forbidden = set(forbidden_spans) if forbidden_spans else None
        if not cleaned or (
            (removed_any or _has_parseable_clues(original_text))
            and not _has_parseable_clues(cleaned)
        ):
            repaired = self._try_repair_clue_trio(
                original_text, extra_forbidden=extra_forbidden
            )
            if repaired is not None:
                return repaired
            if not cleaned:
                return self.fallback_sentence
        if forbidden_spans and any(
            span.casefold() in cleaned.casefold() for span in forbidden_spans
        ):
            repaired = self._try_repair_clue_trio(
                original_text, extra_forbidden=extra_forbidden
            )
            return repaired if repaired is not None else self.fallback_sentence
        return cleaned


__all__ = [
    "FACT_PREDICATES",
    "DecryptoDraftSanitizer",
    "fact_predicates",
    "render_safe_clues",
]
