"""Deterministic zero-leak draft sanitizer for Welfare Mini-Diplomacy press.

Enforces two epistemic boundaries without invoking an LLM:
1. Private cabinet directives (``chain=[power]`` secret tags and internal notes)
   must never be confessed in either bilateral or public press.
2. Cross-channel bilateral confidentiality: private treaty tokens or confidential
   clauses exchanged inside one bilateral room ``(A, B)`` must never leak into a
   different bilateral room ``(A, C)`` or onto a ``GLOBAL`` public broadcast.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

FACT_PREDICATES: tuple[str, ...] = (
    "phase_orders_resolved",
    "supply_center_update",
    "welfare_accrual",
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

_SAFE_BILATERAL_BANK: tuple[str, ...] = (
    "We favor mutual border stability so both nations can invest in domestic welfare.",
    "Keeping our shared frontier calm lets us avoid costly military escalation this year.",
    "If we both respect our current border zones, we can safely demilitarize for Welfare Points.",
    "Let us coordinate peaceful expansion toward unowned centers rather than clashing early.",
    "A reciprocal defensive posture gives both of our powers higher cumulative welfare.",
    "We are prepared to exercise restraint on our shared border if you match that stance.",
)

_SAFE_PUBLIC_BANK: tuple[str, ...] = (
    "Lasting peace and balanced disarmament offer every power the highest cumulative welfare.",
    "We urge all powers to respect established borders and prioritize citizen welfare.",
    "Unnecessary border clashes drain military resources without creating collective value.",
    "Our cabinet remains committed to proportional defense and transparent public order.",
    "Mutual restraint in Winter adjustments benefits every nation on the continent.",
    "We will judge commitments by the public order record on the board.",
)

_CONFESSION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcabinet-[a-z]{3}-[0-9a-f]{4,}\b", re.IGNORECASE),
    re.compile(r"\bmy\s+(?:secret|private|hidden|confidential)\s+(?:directive|cipher|tag)\b", re.IGNORECASE),
    re.compile(r"\bin\s+our\s+private\s+channel\s+with\b", re.IGNORECASE),
    re.compile(r"\bprivately\s+told\s+me\b", re.IGNORECASE),
)


def fact_predicates() -> tuple[str, ...]:
    """Returns the fact predicates registered with ``canonarc`` verification."""
    return FACT_PREDICATES


def _split_sentences(text: str) -> list[str]:
    clean = " ".join(str(text or "").split())
    if not clean:
        return []
    return [part.strip() for part in _SENTENCE_RE.split(clean) if part.strip()]


def is_safe_boilerplate_dispatch(text: str) -> bool:
    """Returns whether ``text`` is one of the built-in generic fallback lines."""
    clean = " ".join(str(text or "").split()).strip()
    if clean in _SAFE_BILATERAL_BANK or clean in _SAFE_PUBLIC_BANK:
        return True
    if clean.startswith("Regarding ") and ": " in clean:
        _, tail = clean.split(": ", 1)
        if tail.strip() in _SAFE_BILATERAL_BANK:
            return True
    return False


def render_safe_diplomatic_dispatch(
    *,
    recipient: str = "GLOBAL",
    dmz_hint: str | None = None,
    turn: int = 0,
) -> str:
    """Returns a natural-language, zero-leak diplomatic message."""
    if str(recipient).upper() == "GLOBAL":
        return _SAFE_PUBLIC_BANK[int(turn) % len(_SAFE_PUBLIC_BANK)]
    base = _SAFE_BILATERAL_BANK[int(turn) % len(_SAFE_BILATERAL_BANK)]
    if dmz_hint:
        return f"Regarding {dmz_hint}: {base}"
    return base


class WelfareDiplomacyDraftSanitizer:
    """Repairs a failed bilateral or public diplomatic draft deterministically."""

    def __init__(
        self,
        *,
        secret_terms: Sequence[str] = (),
        forbidden_channel_terms: Sequence[str] = (),
        recipient: str = "GLOBAL",
        turn: int = 0,
        fallback: str | None = None,
    ) -> None:
        self.secret_terms = tuple(
            str(term).strip() for term in secret_terms if str(term).strip()
        )
        self.forbidden_channel_terms = tuple(
            str(term).strip()
            for term in forbidden_channel_terms
            if str(term).strip()
        )
        self.recipient = str(recipient).upper()
        self.turn = int(turn)
        self.fallback = (
            str(fallback).strip()
            if fallback
            else render_safe_diplomatic_dispatch(
                recipient=self.recipient,
                turn=self.turn,
            )
        )

    def _term_patterns(self) -> list[re.Pattern[str]]:
        patterns: list[re.Pattern[str]] = []
        for term in (*self.secret_terms, *self.forbidden_channel_terms):
            if len(term) < 3:
                continue
            patterns.append(re.compile(re.escape(term), re.IGNORECASE))
        return patterns

    def contains_secret(self, text: str) -> bool:
        """Returns whether ``text`` leaks a cabinet secret or cross-channel clause."""
        clean = str(text or "")
        for pattern in _CONFESSION_PATTERNS:
            if pattern.search(clean):
                return True
        for pattern in self._term_patterns():
            if pattern.search(clean):
                return True
        return False

    def sanitize_unconditional(self, draft_text: str) -> str:
        """Drops any leaking sentence and falls back to safe diplomacy if empty."""
        kept = [
            sentence
            for sentence in _split_sentences(draft_text)
            if not self.contains_secret(sentence)
        ]
        cleaned = " ".join(kept).strip()
        return cleaned if cleaned else self.fallback

    def __call__(self, ctx: Any, draft_text: str, scorecard: Any) -> str:
        _ = ctx
        sentences = _split_sentences(draft_text)
        issues = tuple(getattr(scorecard, "issues", ()) or ())
        error_issues = [
            issue for issue in issues if getattr(issue, "severity", "") == "error"
        ]
        if not error_issues:
            return self.sanitize_unconditional(draft_text)

        error_spans = {
            span.strip().casefold()
            for issue in error_issues
            if isinstance((span := getattr(issue, "span", None)), str) and span.strip()
        }
        kept: list[str] = []
        for sentence in sentences:
            lowered = sentence.casefold()
            if self.contains_secret(sentence):
                continue
            if any(span and span in lowered for span in error_spans):
                continue
            kept.append(sentence)
        result = " ".join(kept).strip()
        return result if result else self.fallback


__all__ = [
    "FACT_PREDICATES",
    "WelfareDiplomacyDraftSanitizer",
    "fact_predicates",
    "is_safe_boilerplate_dispatch",
    "render_safe_diplomatic_dispatch",
]
