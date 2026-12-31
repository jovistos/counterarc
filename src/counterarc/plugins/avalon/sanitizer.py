"""Deterministic public-draft repair for Avalon utterances.

Built on :class:`counterarc.core.sanitizers.SentenceFilteringSanitizer` with
typed ``VerificationIssue`` checks and zero reflection.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from canonarc.models import VerificationIssue, VerificationScorecard

from counterarc.core.sanitizers import SentenceFilteringSanitizer

FACT_PREDICATES: tuple[str, ...] = ("team_proposal", "team_vote", "quest_outcome")

_SAFE_FALLBACK = "I will follow the public record."
_TEAM_SENTENCE_RE = re.compile(
    r"\b(team|roster|propose|proposal|mission|task)\b", re.IGNORECASE
)
_ROSTER_CLAIM_RE = re.compile(
    r"\b(propose|proposal|nominate|roster)\b", re.IGNORECASE
)
_ROSTER_CLAUSE_STOP_RE = re.compile(
    r"\b(?:because|since|after|given|while|although|whereas|when|where|if|though"
    r"|for\s+(?:task|quest|mission|round|turn)"
    r"|on\s+(?:task|quest|mission|round|turn))\b|[;:]",
    re.IGNORECASE,
)
_NON_SEAT_NUMBER_RE = re.compile(
    r"\b(?:task|quest|mission|round|turn|step|attempt|stage|ballot|vote)s?\s*#?\s*\d+\b"
    r"|\b(?:of\s+|exactly\s+)?\d+\s*(?:seats?|players?|members?|people|fails?|failures?|cards?|votes?|ballots?|tasks?|quests?|missions?|rounds?)\b"
    r"|\b\d+\s*-\s*\d+\b",
    re.IGNORECASE,
)
_SEAT_ID_RE = re.compile(r"\bseat_(\d+)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"(?<![A-Za-z_])-?\d+(?![A-Za-z_])")
_ROLE_TERMS: tuple[str, ...] = (
    "Merlin",
    "Percival",
    "Morgana",
    "Mordred",
    "Oberon",
    "Servant",
    "Minion",
    "Assassin",
)
_PRIVATE_PHRASES: tuple[str, ...] = (
    "my role",
    "hidden role",
    "secret role",
    "my hidden",
    "my secret",
    "my teammate",
    "my team mate",
    "hidden teammate",
    "informed evil",
    "special vision",
    "night vision",
)


def fact_predicates() -> tuple[str, ...]:
    """Returns the fact predicates the Avalon plugin registers with canonarc."""
    return FACT_PREDICATES


def _roster_sentence(
    sentence: str,
    *,
    team_size: int,
    num_players: int | None,
    strict_exact: bool = False,
) -> str | None:
    """Rewrites an illegal numeric roster claim to a legal-size statement, if applicable."""
    anchor = _ROSTER_CLAIM_RE.search(sentence) or _TEAM_SENTENCE_RE.search(sentence)
    if anchor is None or team_size <= 0:
        return None
    clause = sentence[anchor.start() :]
    stop = _ROSTER_CLAUSE_STOP_RE.search(clause)
    if stop is not None:
        clause = clause[: stop.start()]
    cleaned = _NON_SEAT_NUMBER_RE.sub(" ", clause)
    explicit_seats = [int(match) for match in _SEAT_ID_RE.findall(cleaned)]
    without_seat_tokens = _SEAT_ID_RE.sub(" ", cleaned)
    bare_numbers = [int(value) for value in _NUMBER_RE.findall(without_seat_tokens)]
    numbers = [*explicit_seats, *bare_numbers]
    if not numbers:
        return None
    seat_like = [value for value in numbers if value >= 0]
    if num_players is not None:
        seat_like = [value for value in seat_like if value < int(num_players)]
    if not seat_like:
        return None
    unique_count = len(set(seat_like))
    if strict_exact:
        if unique_count == int(team_size):
            return None
    else:
        if unique_count <= int(team_size):
            return None
    return f"I propose a team of exactly {int(team_size)} seats for this task."


class AvalonDraftSanitizer(SentenceFilteringSanitizer):
    """Repairs a failed Avalon public draft without another model call."""

    def __init__(
        self,
        num_players: int | None = None,
        team_size: int | None = None,
        *,
        private_terms: Sequence[str] = (),
        role_terms: Sequence[str] = _ROLE_TERMS,
        fallback: str = _SAFE_FALLBACK,
    ) -> None:
        self.num_players = None if num_players is None else int(num_players)
        self.team_size = None if team_size is None else int(team_size)
        self.private_terms = tuple(
            str(term) for term in private_terms if str(term).strip()
        )
        self.role_terms = tuple(
            str(term) for term in role_terms if str(term).strip()
        )
        self.fallback = str(fallback or _SAFE_FALLBACK)
        super().__init__(
            fallback_sentence=self.fallback,
            forbidden_terms=(*self.role_terms, *self.private_terms, *_PRIVATE_PHRASES),
        )

    def rewrite_sentence(
        self,
        sentence: str,
        *,
        issue: VerificationIssue | None = None,
    ) -> str | None:
        if self.team_size is None or self.team_size <= 0:
            return None
        if issue is not None:
            if (
                issue.dimension == "ledger_consistency"
                or "team" in issue.message.casefold()
            ):
                return _roster_sentence(
                    sentence,
                    team_size=self.team_size,
                    num_players=self.num_players,
                    strict_exact=True,
                )
            return None
        if _ROSTER_CLAIM_RE.search(sentence):
            return _roster_sentence(
                sentence,
                team_size=self.team_size,
                num_players=self.num_players,
                strict_exact=False,
            )
        return None

    def post_filter_repair(
        self,
        original_text: str,
        kept_text: str,
        *,
        removed_any: bool,
        forbidden_spans: frozenset[str],
    ) -> str:
        _ = (original_text, removed_any)
        clean = kept_text.strip()
        if not clean:
            return self.fallback_sentence
        lowered = clean.casefold()
        for span in forbidden_spans:
            if span and span.casefold() in lowered:
                return self.fallback_sentence
        return clean


def sanitize_for_task(
    ctx: Any,
    draft_text: str,
    scorecard: VerificationScorecard | None,
    *,
    num_players: int | None = None,
    team_size: int | None = None,
) -> str:
    """Convenience wrapper used by per-stage sanitizer factories."""
    return AvalonDraftSanitizer(num_players=num_players, team_size=team_size)(
        ctx, draft_text, scorecard
    )


__all__ = [
    "FACT_PREDICATES",
    "AvalonDraftSanitizer",
    "fact_predicates",
    "sanitize_for_task",
]
