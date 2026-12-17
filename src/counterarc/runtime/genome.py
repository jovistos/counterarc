"""Bounded evolvable harness genome and the Generation-0 seed.

Only five artifacts are evolvable. The engine boundaries, verification rules,
environment legality checks, and sandbox limits are immutable core code and
never live in a genome.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

GENOME_SLOT_NAMES: tuple[str, ...] = (
    "belief_features.py",
    "dominance_shield.py",
    "rollout_scorer.py",
    "strategic_playbook.md",
    "persuasion_framer.md",
)

BELIEF_FEATURES_PY = '''def extract_belief_features(payload):
    action = payload.get("action")
    context = payload.get("context") or {}
    seen_actions = context.get("seen_actions") or []
    return {
        "action": action,
        "novelty": 0.0 if action in seen_actions else 1.0,
        "public_weight": float(context.get("public_weight", 1.0)),
        "strategic_weight": float(context.get("strategic_weight", 1.0)),
    }
'''

DOMINANCE_SHIELD_PY = '''def filter_dominated_actions(payload):
    actions = list(payload.get("actions") or [])
    objectives = list(payload.get("objectives") or ["total_value"])
    keep = []
    for candidate in actions:
        if candidate.get("catastrophic"):
            continue
        candidate_id = candidate.get("action_id")
        dominated = False
        for other in actions:
            if other is candidate:
                continue
            if other.get("catastrophic"):
                continue
            at_least = all(
                float(other.get(objective, 0.0)) >= float(candidate.get(objective, 0.0))
                for objective in objectives
            )
            strictly_better = any(
                float(other.get(objective, 0.0)) > float(candidate.get(objective, 0.0))
                for objective in objectives
            )
            if at_least and strictly_better:
                dominated = True
                break
        if not dominated:
            keep.append(candidate_id)
    return keep
'''

ROLLOUT_SCORER_PY = '''def score_leaf_state(payload):
    leaf = payload.get("leaf") or {}
    if bool(leaf.get("terminal", False)):
        return 0.0
    base = float(leaf.get("value", 0.0))
    confidence = float(leaf.get("confidence", 1.0))
    support = float(leaf.get("support", 1.0))
    risk = float(leaf.get("risk", 0.0))
    return base * confidence * support - risk
'''

STRATEGIC_PLAYBOOK_MD = """# Strategic playbook (Generation 0)

- Track what the public record can explain. An action that looks surprising
  under the public record is informative; an action that echoes the current
  public consensus is weak evidence.
- Separate what is true from what is publicly defensible. Prefer plans that
  improve the public explanation without exposing private knowledge.
- When several partners share a common-knowledge group, coordinate on the
  deterministic public-history roles instead of copying one another.
- Treat terminal transitions as having zero continuation value. Do not spend
  credibility on a move whose future branch ends immediately.
- Report calibrated posteriors. A strong accusation needs evidence that
  discriminates between hypotheses, not repetition of a public bloc.
"""

PERSUASION_FRAMER_MD = """# Credible persuasion framing (Generation 0)

- Lead with the public fact an observer can check, then state the inference.
- Argue for the focal goal whose premises are most plausible under the public
  record, not merely the goal with the highest private utility.
- Never cite a private observation, a hidden teammate, or an unpierced cover.
- Mark affirmative and negative commitments explicitly so later behavior can be
  audited for continuity.
- Prefer concrete public evidence over rhetorical presuppositions; a question
  that assumes a secret still leaks the secret.
"""

GEN0_SLOTS: Mapping[str, str] = MappingProxyType(
    {
        "belief_features.py": BELIEF_FEATURES_PY,
        "dominance_shield.py": DOMINANCE_SHIELD_PY,
        "rollout_scorer.py": ROLLOUT_SCORER_PY,
        "strategic_playbook.md": STRATEGIC_PLAYBOOK_MD,
        "persuasion_framer.md": PERSUASION_FRAMER_MD,
    }
)


@dataclass(frozen=True)
class HarnessGenome:
    """Immutable snapshot of the bounded evolvable artifacts."""

    genome_id: str
    generation: int = 0
    parent_ids: tuple[str, ...] = ()
    slots: Mapping[str, str] = field(default_factory=lambda: MappingProxyType(dict(GEN0_SLOTS)))

    def __post_init__(self) -> None:
        object.__setattr__(self, "parent_ids", tuple(str(parent) for parent in self.parent_ids))
        clean_slots = {str(key): str(value) for key, value in dict(self.slots).items()}
        object.__setattr__(self, "slots", MappingProxyType(clean_slots))

    def slot(self, name: str) -> str:
        if name not in self.slots:
            raise KeyError(f"unknown genome slot {name!r}")
        return self.slots[name]

    def with_slot(self, name: str, value: str) -> HarnessGenome:
        slots = dict(self.slots)
        slots[name] = str(value)
        return HarnessGenome(
            genome_id=self.genome_id,
            generation=self.generation,
            parent_ids=self.parent_ids,
            slots=slots,
        )

    def with_slots(
        self,
        updates: Mapping[str, str],
        *,
        genome_id: str | None = None,
        generation: int | None = None,
        parent_ids: Sequence[str] | None = None,
    ) -> HarnessGenome:
        slots = dict(self.slots)
        slots.update({str(key): str(value) for key, value in updates.items()})
        return HarnessGenome(
            genome_id=self.genome_id if genome_id is None else str(genome_id),
            generation=self.generation if generation is None else int(generation),
            parent_ids=self.parent_ids if parent_ids is None else tuple(parent_ids),
            slots=slots,
        )

    def content_hash(self) -> str:
        digest = hashlib.sha256()
        for name in sorted(self.slots):
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(self.slots[name].encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "generation": self.generation,
            "parent_ids": list(self.parent_ids),
            "slots": dict(self.slots),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HarnessGenome:
        return cls(
            genome_id=str(payload["genome_id"]),
            generation=int(payload.get("generation", 0)),
            parent_ids=tuple(str(parent) for parent in payload.get("parent_ids", ())),
            slots={str(key): str(value) for key, value in dict(payload.get("slots", {})).items()},
        )

    # Pydantic-shaped conveniences so callers can treat genomes uniformly with
    # the other core value objects.
    def model_dump(self) -> dict[str, Any]:
        return self.to_dict()

    def model_copy(self, *, update: Mapping[str, Any] | None = None) -> HarnessGenome:
        payload = self.to_dict()
        if update:
            payload.update(update)
        return HarnessGenome.from_dict(payload)


GEN0_GENOME = HarnessGenome(
    genome_id="gen0-counterarc",
    generation=0,
    parent_ids=(),
    slots=GEN0_SLOTS,
)

__all__ = [
    "BELIEF_FEATURES_PY",
    "DOMINANCE_SHIELD_PY",
    "GEN0_GENOME",
    "GEN0_SLOTS",
    "GENOME_SLOT_NAMES",
    "HarnessGenome",
    "PERSUASION_FRAMER_MD",
    "ROLLOUT_SCORER_PY",
    "STRATEGIC_PLAYBOOK_MD",
]
