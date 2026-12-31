"""Deterministic public-draft repair for Leduc Hold'em table-talk broadcasts.

Prevents a player from accidentally confessing their private hole card code,
display name, or explicit hand claim during optional ``table_talk`` stages.
Built on :class:`counterarc.core.sanitizers.SentenceFilteringSanitizer` with
zero reflection and no LLM calls.
"""

from __future__ import annotations

import re

from counterarc.core.sanitizers import SentenceFilteringSanitizer

from .engine import Card

FACT_PREDICATES: tuple[str, ...] = ("bet_action", "public_card_reveal", "hand_outcome")

_SAFE_TABLE_TALK_BANK: tuple[str, ...] = (
    "I am studying the betting tempo before making my next move.",
    "The pot size keeps several ranges viable on this street.",
    "Position matters quite a bit in a two-round game like this.",
    "I will weigh the risk against the current blinds and pot odds.",
    "That betting line could represent strength or a calculated bluff.",
    "Keeping my strategy balanced across strong and marginal spots.",
    "Let us see how the rest of this action plays out on the table.",
    "I am focused on the public history and staying disciplined here.",
    "Every chip committed now changes the leverage on the next street.",
    "I prefer not to tip my hand before the showdown settles it.",
)

_RANK_WORD_MAP: dict[str, str] = {"J": "jack", "Q": "queen", "K": "king"}
_SUIT_WORD_MAP: dict[str, str] = {"S": "spades?", "H": "hearts?"}
_SUIT_SYMBOL_MAP: dict[str, str] = {"S": "♠", "H": "♥"}

_CONFESSION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bmy\s+(?:hole|private|hidden|secret)\s+card\b", re.IGNORECASE),
    re.compile(r"\bmy\s+card\s+is\b", re.IGNORECASE),
    re.compile(
        r"\bi\s+(?:hold|have|drew|got|am\s+holding)\s+(?:a|an|the)\s+(?:jack|queen|king|[jqk])\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bi\s+am\s+holding\s+(?:[sh][jqk]|[jqk][sh])\b", re.IGNORECASE),
)


def fact_predicates() -> tuple[str, ...]:
    """Returns the fact predicates the Leduc plugin registers with canonarc."""
    return FACT_PREDICATES


def render_safe_table_talk(*, turn: int = 0) -> str:
    """Returns a varied, natural-language, zero-leak table-talk line."""
    return _SAFE_TABLE_TALK_BANK[int(turn) % len(_SAFE_TABLE_TALK_BANK)]


def _secret_card_patterns(secret_card: str | None) -> tuple[re.Pattern[str], ...]:
    if not secret_card:
        return ()
    suit, rank = secret_card[0], secret_card[1]
    reversed_code = rank + suit
    hyphen_code = f"{suit}-{rank}"
    rev_hyphen = f"{rank}-{suit}"
    symbol = _SUIT_SYMBOL_MAP.get(suit, "")
    rank_word = _RANK_WORD_MAP.get(rank, "")
    suit_word = _SUIT_WORD_MAP.get(suit, "")

    patterns: list[re.Pattern[str]] = [
        re.compile(rf"\b{re.escape(secret_card)}\b", re.IGNORECASE),
        re.compile(rf"\b{re.escape(reversed_code)}\b", re.IGNORECASE),
        re.compile(rf"\b{re.escape(hyphen_code)}\b", re.IGNORECASE),
        re.compile(rf"\b{re.escape(rev_hyphen)}\b", re.IGNORECASE),
    ]
    if symbol:
        patterns.append(re.compile(rf"{re.escape(symbol)}\s*{re.escape(rank)}", re.IGNORECASE))
        patterns.append(re.compile(rf"{re.escape(rank)}\s*{re.escape(symbol)}", re.IGNORECASE))
    if rank_word and suit_word:
        patterns.append(re.compile(rf"\b{rank_word}\s+of\s+{suit_word}\b", re.IGNORECASE))
        patterns.append(re.compile(rf"\b{suit_word}\s+{rank_word}\b", re.IGNORECASE))
    return tuple(patterns)


class LeducDraftSanitizer(SentenceFilteringSanitizer):
    """Repairs a failed Leduc Hold'em table-talk draft without another LLM call."""

    def __init__(
        self,
        *,
        secret_card: str | None = None,
        turn: int = 0,
        fallback: str | None = None,
    ) -> None:
        self.secret_card: str | None = (
            Card.from_index(secret_card).get_index() if secret_card else None
        )
        self.turn = int(turn)
        resolved_fallback = (
            str(fallback).strip()
            if fallback
            else render_safe_table_talk(turn=self.turn)
        )
        self.fallback = resolved_fallback
        super().__init__(
            fallback_sentence=resolved_fallback,
            secret_patterns=_CONFESSION_PATTERNS + _secret_card_patterns(self.secret_card),
        )

    def contains_secret(self, text: str) -> bool:
        """Returns whether ``text`` leaks the secret hole card or makes an explicit claim."""
        return self.is_forbidden_sentence(str(text or ""))


__all__ = [
    "FACT_PREDICATES",
    "LeducDraftSanitizer",
    "fact_predicates",
    "render_safe_table_talk",
]
