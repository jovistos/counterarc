"""Unified two-projection discourse stance extractor.

Provides one canonical clause splitter, negation handler, and verb lexicon that
projects onto both:
1. 6-predicate commitment specs (``protect``, ``support``, ``trust``,
   ``include``, ``accuse``, ``promise``) for ``WorldMemoryAdapter`` and
   ``ContradictionDetector`` (permitting self-targets and excluding hedged
   suspicion).
2. 4-pair relational claims (``accuse/deny``, ``vouch/affirm``,
   ``include/include``, ``exclude/exclude``) for Bayesian listener updates
   (excluding self-targets and ``promise``, including hedged ``suspect``).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .channels import SpeechActSpec

CommitmentPredicate = Literal[
    "protect", "support", "trust", "include", "accuse", "promise"
]
CommitmentPolarity = Literal["affirm", "deny", "include", "exclude", "promise"]
RelationalClaimKind = Literal["accuse", "vouch", "include", "exclude"]
RelationalPolarity = Literal["affirm", "deny", "include", "exclude"]

_APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u02bc]")

_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;]+|\b(?:but|however|while|whereas)\b"
    r"|\band\b(?=\s+(?:i|we|you|they|also|definitely|strongly|now|still|"
    r"do|don't|won't|will|would|wouldn't|can't|cannot|not|no|never|"
    r"support|approve|endorse|trust|vouch|protect|include|put|add|promise|"
    r"oppose|reject|distrust|accuse|suspect|exclude|leave|keep|remove)\b)",
    flags=re.IGNORECASE,
)

_NEGATED_POSITIVE_RE = re.compile(
    r"\b(?:won't|will not|wouldn't|would not|do not|don't|cannot|can't|never|not|no longer)\b"
    r"[\w\s-]{0,24}"
    r"\b(support|approve|trust|vouch|protect|include|put|add|endorse|promise)\b"
)
_NEGATED_HOSTILE_RE = re.compile(
    r"\b(?:won't|will not|wouldn't|would not|do not|don't|cannot|can't|never|not|no longer)\b"
    r"[\w\s-]{0,24}"
    r"\b(oppose|reject|distrust|accuse|suspect|exclude|leave out|keep out|remove)\b"
)


class ParsedDiscourseAct(BaseModel):
    """One structured stance extracted from a single natural-language clause."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    speaker_id: str
    target_id: str
    predicate: CommitmentPredicate
    polarity: CommitmentPolarity
    is_hedged: bool = False
    clause: str = ""


class DiscourseStanceExtractor:
    """Domain-neutral discourse parser with two explicit projections."""

    @classmethod
    def parse(
        cls,
        text: str,
        *,
        speaker_id: str,
        known_entities: Collection[str],
    ) -> tuple[ParsedDiscourseAct, ...]:
        """Parses verified prose into rich :class:`ParsedDiscourseAct` items."""
        clean = _APOSTROPHE_RE.sub("'", str(text)).strip()
        if not clean:
            return ()
        clauses = [part.strip() for part in _CLAUSE_SPLIT_RE.split(clean) if part.strip()]
        entity_list = sorted(
            (str(entity) for entity in known_entities if str(entity)),
            key=lambda item: (-len(item), item),
        )
        speaker = str(speaker_id)
        acts: list[ParsedDiscourseAct] = []
        seen: set[tuple[str, str, str, bool]] = set()

        for clause in clauses:
            targets = [
                entity
                for entity in entity_list
                if re.search(
                    rf"(?<![A-Za-z0-9_]){re.escape(entity)}(?![A-Za-z0-9_])",
                    clause,
                    flags=re.IGNORECASE,
                )
            ]
            if not targets:
                continue
            lowered = clause.casefold()
            matches: list[tuple[CommitmentPredicate, CommitmentPolarity, bool]] = []

            neg_pos = _NEGATED_POSITIVE_RE.search(lowered)
            neg_hostile = (
                _NEGATED_HOSTILE_RE.search(lowered) if neg_pos is None else None
            )
            if neg_pos is not None:
                verb = neg_pos.group(1)
                if verb == "promise":
                    pass
                elif verb in {"include", "put", "add"}:
                    matches.append(("include", "exclude", False))
                elif verb == "protect":
                    matches.append(("protect", "deny", False))
                elif verb in {"trust", "vouch"}:
                    matches.append(("trust", "deny", False))
                else:
                    matches.append(("support", "deny", False))
            elif neg_hostile is not None:
                verb = neg_hostile.group(1)
                if verb in {"accuse", "suspect"}:
                    pass
                elif verb in {"exclude", "leave out", "keep out", "remove"}:
                    matches.append(("include", "include", False))
                elif verb == "distrust":
                    matches.append(("trust", "affirm", False))
                else:
                    matches.append(("support", "affirm", False))
            elif (
                hostile_match := re.search(
                    r"\b(oppose|reject|distrust|accuse)\b", lowered
                )
            ) is not None:
                hostile_verb = hostile_match.group(1)
                if hostile_verb == "accuse":
                    matches.append(("accuse", "deny", False))
                elif hostile_verb == "distrust":
                    matches.append(("trust", "deny", False))
                else:
                    matches.append(("support", "deny", False))
            elif re.search(r"\bsuspect\b", lowered):
                matches.append(("accuse", "deny", True))
            elif re.search(r"\b(?:exclude|leave out|keep out|remove)\b", lowered):
                matches.append(("include", "exclude", False))
            elif re.search(r"\b(?:include|put|add)\b", lowered):
                matches.append(("include", "include", False))
            elif re.search(r"\bprotect\b", lowered):
                matches.append(("protect", "affirm", False))
            elif re.search(r"\b(?:trust|vouch)\b", lowered):
                matches.append(("trust", "affirm", False))
            elif re.search(r"\b(?:support|approve|endorse)\b", lowered):
                matches.append(("support", "affirm", False))
            elif re.search(r"\bpromise\b", lowered):
                matches.append(("promise", "promise", False))

            for target in targets:
                for predicate, polarity, is_hedged in matches:
                    key = (predicate, polarity, target.casefold(), is_hedged)
                    if key in seen:
                        continue
                    seen.add(key)
                    acts.append(
                        ParsedDiscourseAct(
                            speaker_id=speaker,
                            target_id=target,
                            predicate=predicate,
                            polarity=polarity,
                            is_hedged=is_hedged,
                            clause=clause,
                        )
                    )
        return tuple(acts)

    @classmethod
    def to_commitment_specs(
        cls,
        acts: Sequence[ParsedDiscourseAct],
    ) -> tuple[SpeechActSpec, ...]:
        """Projects parsed acts onto 6-predicate commitment specs (excluding hedged suspicion)."""
        specs: list[SpeechActSpec] = []
        seen: set[tuple[str, str, str]] = set()
        for act in acts:
            if act.is_hedged:
                continue
            key = (act.predicate, act.polarity, act.target_id.casefold())
            if key in seen:
                continue
            seen.add(key)
            specs.append(
                SpeechActSpec(
                    predicate=act.predicate,
                    polarity=act.polarity,
                    target_ids=(act.target_id,),
                    summary=act.clause,
                )
            )
        return tuple(specs)

    @classmethod
    def to_relational_stances(
        cls,
        acts: Sequence[ParsedDiscourseAct],
    ) -> tuple[tuple[RelationalClaimKind, RelationalPolarity, str], ...]:
        """Projects parsed acts onto the 4 ``RelationalClaimOp`` stance pairs."""
        results: list[tuple[RelationalClaimKind, RelationalPolarity, str]] = []
        seen: set[tuple[str, str, str]] = set()
        for act in acts:
            if (
                act.target_id.casefold() == act.speaker_id.casefold()
                or act.predicate == "promise"
            ):
                continue
            claim_kind: RelationalClaimKind
            polarity: RelationalPolarity
            if act.predicate == "include" and act.polarity == "include":
                claim_kind, polarity = "include", "include"
            elif act.predicate == "include" and act.polarity == "exclude":
                claim_kind, polarity = "exclude", "exclude"
            elif act.polarity == "deny":
                claim_kind, polarity = "accuse", "deny"
            elif act.polarity == "affirm":
                claim_kind, polarity = "vouch", "affirm"
            else:
                continue
            seen_key = (claim_kind, polarity, act.target_id.casefold())
            if seen_key in seen:
                continue
            seen.add(seen_key)
            results.append((claim_kind, polarity, act.target_id))
        return tuple(results)


def extract_relational_stances(
    text: str,
    *,
    actor_id: str,
    entities: Collection[str],
) -> tuple[tuple[RelationalClaimKind, RelationalPolarity, str], ...]:
    """Extracts ``(claim_kind, polarity, target_id)`` stances from verified text."""
    acts = DiscourseStanceExtractor.parse(
        text, speaker_id=actor_id, known_entities=entities
    )
    return DiscourseStanceExtractor.to_relational_stances(acts)


__all__ = [
    "CommitmentPolarity",
    "CommitmentPredicate",
    "DiscourseStanceExtractor",
    "ParsedDiscourseAct",
    "RelationalClaimKind",
    "RelationalPolarity",
    "extract_relational_stances",
]
