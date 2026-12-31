"""Commitment parsing and breach event models for ``runtime.memory``.

Delegates all regex clause splitting and negation handling to
:class:`counterarc.core.discourse.DiscourseStanceExtractor` (6-predicate
commitment projection) so commitment tracking and relational claim tracking
share one parser without duplicate regex lexicons.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Sequence

from canonarc.models import CommitmentRecord
from pydantic import BaseModel, ConfigDict

from counterarc.core.channels import SpeechActSpec
from counterarc.core.discourse import (
    DiscourseStanceExtractor,
    extract_relational_stances,
)

CommitmentKey = tuple[str, tuple[str, ...]]


def commitment_key(predicate: str, target_ids: Sequence[str]) -> CommitmentKey:
    """Canonical typed key ``(predicate, sorted_targets)`` for active commitments."""
    return (str(predicate), tuple(sorted(str(target) for target in target_ids)))


class OpponentBreachEvent(BaseModel):
    """A newly detected commitment breach or cross-channel facade reversal."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    actor_id: str
    step: int
    commitment_id: str
    predicate: str = ""
    polarity: str = ""
    target_ids: tuple[str, ...] = ()
    channel_scope: str = ""
    summary: str = ""
    kind: str = "commitment_breach"


class CommitmentParser:
    """Deterministic extraction of explicit commitments from an utterance."""

    @classmethod
    def extract_stances(
        cls,
        text: str,
        *,
        actor_id: str,
        entities: Collection[str],
    ) -> tuple[tuple[str, str, str], ...]:
        """Extracts ``(claim_kind, polarity, target_id)`` stances from verified prose."""
        return extract_relational_stances(text, actor_id=actor_id, entities=entities)

    @classmethod
    def extract(
        cls,
        text: str,
        *,
        actor_id: str,
        entities: Collection[str],
        step: int,
    ) -> tuple[CommitmentRecord, ...]:
        """Extracts 6-predicate :class:`CommitmentRecord` entries via ``DiscourseStanceExtractor``."""
        acts = DiscourseStanceExtractor.parse(
            text, speaker_id=str(actor_id), known_entities=entities
        )
        specs = DiscourseStanceExtractor.to_commitment_specs(acts)
        records: list[CommitmentRecord] = []
        for spec in specs:
            target = spec.target_ids[0] if spec.target_ids else ""
            digest = hashlib.sha1(
                f"{step}:{actor_id}:{spec.predicate}:{spec.polarity}:{target}:{spec.summary}".encode()
            ).hexdigest()
            records.append(
                CommitmentRecord(
                    commitment_id=f"c_{digest[:12]}",
                    actor_id=str(actor_id),
                    predicate=str(spec.predicate),
                    polarity=spec.polarity,
                    target_ids=tuple(str(t) for t in spec.target_ids),
                    step=int(step),
                    metadata={
                        "source": "utterance",
                        "summary": str(spec.summary)[:200],
                    },
                )
            )
        return tuple(records)

    @classmethod
    def from_speech_acts(
        cls,
        acts: Sequence[SpeechActSpec],
        *,
        actor_id: str,
        step: int,
        source: str = "structured_speech_act",
    ) -> tuple[CommitmentRecord, ...]:
        records: list[CommitmentRecord] = []
        for act in acts:
            for target in act.target_ids or ("",):
                digest = hashlib.sha1(
                    f"{step}:{actor_id}:{act.predicate}:{act.polarity}:{target}".encode()
                ).hexdigest()
                records.append(
                    CommitmentRecord(
                        commitment_id=f"c_{digest[:12]}",
                        actor_id=str(actor_id),
                        predicate=str(act.predicate),
                        polarity=act.polarity,
                        target_ids=(str(target),) if target else (),
                        step=int(step),
                        metadata={
                            "source": source,
                            "summary": act.summary[:200],
                        },
                    )
                )
        return tuple(records)


__all__ = [
    "CommitmentKey",
    "CommitmentParser",
    "OpponentBreachEvent",
    "commitment_key",
]
