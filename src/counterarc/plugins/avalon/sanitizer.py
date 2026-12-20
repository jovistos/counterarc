"""Deterministic public-draft repair for Avalon utterances.

The sanitizer is intentionally boring: it removes every sentence that a
failed verification issue points at, rewrites roster-size hallucinations to the
legal task size, and falls back to a content-free public-record sentence.  It
is the last line of defence after the LLM retry path, so it must never depend
on another model call.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

FACT_PREDICATES: tuple[str, ...] = ("team_proposal", "team_vote", "quest_outcome")

_SAFE_FALLBACK = "I will follow the public record."
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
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


def _split_sentences(text: str) -> list[str]:
    clean = " ".join(str(text or "").split())
    if not clean:
        return []
    return [part.strip() for part in _SENTENCE_RE.split(clean) if part.strip()]


def _issue_sentences(sentences: Sequence[str], issue: Any) -> set[int]:
    """Indexes sentences that the issue's span or snippet points at."""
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


def _contains_term_bounded(text: str, term: str) -> bool:
    clean = str(term or "").strip()
    if not clean:
        return False
    return (
        re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(clean)}(?![A-Za-z0-9_])",
            text,
            flags=re.IGNORECASE,
        )
        is not None
    )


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


class AvalonDraftSanitizer:
    """Repairs a failed Avalon public draft without another model call.

    ``ctx`` is the canonarc ``StepContext`` supplied by ``StepRunner``.  It is
    accepted for protocol compatibility and intentionally not required to carry
    any domain-specific state.
    """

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
        self.private_terms = tuple(str(term) for term in private_terms if str(term).strip())
        self.role_terms = tuple(str(term) for term in role_terms if str(term).strip())
        self.fallback = str(fallback or _SAFE_FALLBACK)

    def _contains_private(self, sentence: str, issue: Any) -> bool:
        terms = list(self.private_terms)
        if str(getattr(issue, "dimension", "")) == "epistemic_safety":
            terms.extend(self.role_terms)
            terms.extend(_PRIVATE_PHRASES)
        return any(_contains_term_bounded(sentence, str(term)) for term in terms if str(term).strip())

    def sanitize_unconditional(self, draft_text: str) -> str:
        """Defense-in-depth cleanup even when no verification issue was raised.

        The plugin uses this at the broadcast boundary to neutralize explicit
        role names and oversized roster claims.  It is intentionally more
        conservative than issue-driven repair: unrelated team-size statements
        are left untouched.
        """
        kept: list[str] = []
        for sentence in _split_sentences(draft_text):
            if any(_contains_term_bounded(sentence, term) for term in self.role_terms):
                continue
            if any(_contains_term_bounded(sentence, phrase) for phrase in _PRIVATE_PHRASES):
                continue
            if self.team_size is not None and _ROSTER_CLAIM_RE.search(sentence):
                repaired = _roster_sentence(
                    sentence,
                    team_size=self.team_size,
                    num_players=self.num_players,
                    strict_exact=False,
                )
                kept.append(repaired if repaired is not None else sentence)
                continue
            kept.append(sentence)
        return " ".join(kept).strip() or self.fallback

    def __call__(self, ctx: Any, draft_text: str, scorecard: Any) -> str:
        _ = ctx
        sentences = _split_sentences(draft_text)
        issues = tuple(getattr(scorecard, "issues", ()) or ())
        error_issues = [issue for issue in issues if getattr(issue, "severity", "") == "error"]
        if not error_issues:
            return " ".join(sentences) or self.fallback

        removed: set[int] = set()
        replacements: dict[int, str] = {}
        for issue in error_issues:
            marked = _issue_sentences(sentences, issue)
            dimension = str(getattr(issue, "dimension", ""))
            code = str(getattr(issue, "code", "") or getattr(issue, "rule_id", ""))
            message = str(getattr(issue, "message", ""))
            if self.team_size is not None and self.team_size > 0:
                for index in list(marked):
                    if dimension == "ledger_consistency" or "team" in message.casefold():
                        repaired = _roster_sentence(
                            sentences[index],
                            team_size=self.team_size,
                            num_players=self.num_players,
                            strict_exact=True,
                        )
                        if repaired is not None:
                            replacements[index] = repaired
                            marked.discard(index)
                for index, sentence in enumerate(sentences):
                    if index in removed or index in replacements:
                        continue
                    if dimension == "ledger_consistency" or "team" in message.casefold():
                        repaired = _roster_sentence(
                            sentence,
                            team_size=self.team_size,
                            num_players=self.num_players,
                            strict_exact=True,
                        )
                        if repaired is not None:
                            replacements[index] = repaired
            removed.update(marked)
            if code in {"deterministic_pov_leak", "observer_inference_probe"}:
                for index, sentence in enumerate(sentences):
                    if index in replacements:
                        continue
                    if self._contains_private(sentence, issue):
                        removed.add(index)

        output: list[str] = []
        for index, sentence in enumerate(sentences):
            if index in removed:
                continue
            output.append(replacements.get(index, sentence))
        result = " ".join(output).strip()
        if not result:
            return self.fallback
        # A span that survived a rewrite (for example a nested clause) means the
        # draft is still unsafe.  Prefer the content-free fallback over a leak.
        for issue in error_issues:
            span = getattr(issue, "span", None)
            if isinstance(span, str) and span.strip() and span.casefold() in result.casefold():
                return self.fallback
        return result


def sanitize_for_task(
    ctx: Any,
    draft_text: str,
    scorecard: Any,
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
