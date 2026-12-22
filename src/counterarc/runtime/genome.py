"""Bounded evolvable harness genome and the Generation-0 seed.

Only five cognitive slots are evolvable. Environment rules, observation scope
filtering, verification pillars, sandbox limits, hard catastrophic pruning,
terminal zero-continuation, credal-interval Pareto dominance, and Bayesian
mixture normalization are immutable CounterArc Core invariants and never live
in a genome.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

GENOME_SLOT_NAMES: tuple[str, ...] = (
    "likelihood_modulator.py",
    "leaf_evaluator.py",
    "frontier_policy.py",
    "strategic_playbook.md",
    "persuasion_framer.md",
)

LIKELIHOOD_MODULATOR_PY = '''def modulate_observation(payload):
    return {
        "evidence_sharpness": 1.0,
        "strategic_bias": 1.0,
        "noise_blend": 0.0,
    }
'''

LEAF_EVALUATOR_PY = '''def score_nonterminal_leaf(payload):
    value = float(payload["value"])
    confidence = float(payload["confidence"])
    support = float(payload["support"])
    risk = float(payload["risk"])
    return value * confidence * support - risk
'''

FRONTIER_POLICY_PY = '''def appraise_frontier(payload):
    actions = payload["actions"]
    scores = {
        action["action_id"]: float(action["unconditional_signal"]) + float(action["continuation_value"])
        for action in actions
    }
    return {
        "credal_conservatism": 1.0,
        "dominance_epsilon": 0.0,
        "priority_scores": scores,
        "soft_veto_ids": [],
    }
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
- Mark affirmative and negative commitments explicitly so later behavior stays
  auditably continuous.
- Prefer concrete public evidence over rhetorical presuppositions; a question
  that assumes a secret still leaks the secret.
- Refer to participants by their public seat identifiers and public behavior
  rather than private card titles or hidden vision mechanics.
"""

GEN0_SLOTS: Mapping[str, str] = MappingProxyType(
    {
        "likelihood_modulator.py": LIKELIHOOD_MODULATOR_PY,
        "leaf_evaluator.py": LEAF_EVALUATOR_PY,
        "frontier_policy.py": FRONTIER_POLICY_PY,
        "strategic_playbook.md": STRATEGIC_PLAYBOOK_MD,
        "persuasion_framer.md": PERSUASION_FRAMER_MD,
    }
)

HARNESS_ARCHITECTURE_OVERVIEW = """CounterArcAgent executes a 5-slot epistemic decision loop on top of CounterArc Core and canonarc:
1. likelihood_modulator.py modulates step-level Bayesian evidence tempering (evidence_sharpness, strategic_bias, noise_blend) in HeterogeneousBeliefTracker using Core-computed action telemetry (true frequencies, transitions, choice_count, intrinsic likelihood spread, space_kind). Core owns normalized L0/L1/L2 actor-mixture updates and automatically skips forced 1-choice observations.
2. leaf_evaluator.py scores guaranteed non-terminal, Core-normalized outcome branches in SpeculativeSignalingPlanner. Core short-circuits all terminal transitions to 0.0 and aggregates expected_risk and expected_confidence automatically.
3. frontier_policy.py parameterizes Core's credal-interval Pareto dominance shield (credal_conservatism in [0, 1], dominance_epsilon >= 0, per-action priority_scores, and optional soft_veto_ids). Core unconditionally removes catastrophic actions and runs the exact interval Pareto operator.
4. strategic_playbook.md is injected under `PLAYBOOK:` into action selection (and speech framing) alongside POV timeline facts, calibrated posteriors, group coordination roles, and the ranked undominated action frontier.
5. persuasion_framer.md is injected ONLY on speech stages under `PERSUASION FRAMING:` (alongside CrediblePersuasionFramer's public-evidence brief and Core's fixed harness-confidentiality system prompt) before canonarc's four verification pillars gate or sanitize the utterance."""

GENOME_SLOT_CONTRACTS: Mapping[str, str] = MappingProxyType(
    {
        "likelihood_modulator.py": (
            "Pure function `modulate_observation(payload: dict) -> dict` (sandboxed: pure math only, no I/O).\n"
            "Core skips forced singleton actions (`choice_count <= 1`) automatically and updates L0/L1/L2 actor "
            "mixtures using strictly normalized Bayesian evidences.\n"
            "Guaranteed `payload` keys:\n"
            "  - 'action': str, 'actor_id': str, 'observer_id': str\n"
            "  - 'space_kind': 'public' | 'focal' | 'group', 'is_self_actor': bool\n"
            "  - 'choice_count': int (len of legal_actions; 0 if unspecified)\n"
            "  - 'actor_action_count': int (true prior count of this action by actor), 'actor_total_actions': int, "
            "'actor_action_share': float, 'is_novel_for_actor': bool\n"
            "  - 'table_action_count': int (cross-seat count), 'table_action_share': float\n"
            "  - 'last_actor_action': str | None, 'last_table_action': str | None\n"
            "  - 'likelihood_spread': float (max - min across labels), 'likelihood_tv_from_uniform': float\n"
            "  - 'domain_context': dict (canonical plugin stage/action metadata)\n"
            "Consumed return keys (all optional; Core clamps to safe finite bounds):\n"
            "  - 'evidence_sharpness': float in [0.0, 4.0] (default 1.0; <1 damps coerced/consensus moves, >1 sharpens costly tells)\n"
            "  - 'strategic_bias': float in [0.25, 4.0] (default 1.0; tilts L2 strategic vs L1 consensus component)\n"
            "  - 'noise_blend': float in [0.0, 0.95] (default 0.0; blends step likelihood toward uniform L0)."
        ),
        "leaf_evaluator.py": (
            "Pure function `score_nonterminal_leaf(payload: dict) -> float` (sandboxed: pure math only, no I/O).\n"
            "Core short-circuits all terminal actions/branches to 0.0 before calling this slot and pre-normalizes all numeric inputs.\n"
            "Guaranteed `payload` keys:\n"
            "  - 'value': float, 'confidence': float in [0, 1], 'support': float >= 0, 'risk': float >= 0\n"
            "  - 'outcome': str, 'branch_probability': float in [0, 1], 'action_id': str, 'focal_id': str\n"
            "  - 'domain_features': dict (plugin-specific leaf diagnostics)\n"
            "Return value: finite float continuation utility (Core clamps outliers to [-10.0, 10.0])."
        ),
        "frontier_policy.py": (
            "Pure function `appraise_frontier(payload: dict) -> dict` (sandboxed: pure math only, no I/O).\n"
            "Core unconditionally removes catastrophic actions BEFORE calling this slot and executes the exact "
            "credal-interval Pareto dominance operator AFTERWARD across (unconditional_signal, continuation_value, safety_value).\n"
            "Guaranteed `payload` keys:\n"
            "  - 'actions': list[dict] of non-catastrophic candidates, each with: 'action_id': str, "
            "'unconditional_signal': float, 'public_exposure': float, 'ally_bonus': float, "
            "'commitment_breaches': int, 'continuation_value': float, 'continuation_lower': float, "
            "'continuation_upper': float, 'expected_risk': float, 'expected_confidence': float, "
            "'terminal_transition': bool, 'domain_features': dict\n"
            "  - 'focal_id': str, 'focal_entropy': float, 'public_entropy': float\n"
            "Consumed return keys (all optional; Core enforces non-empty frontier):\n"
            "  - 'credal_conservatism': float in [0.0, 1.0] (default 1.0; 1.0 uses full [lower, upper] credal bounds)\n"
            "  - 'dominance_epsilon': float >= 0.0 (default 0.0; margin required to declare strict dominance)\n"
            "  - 'priority_scores': dict[str, float] ranking surviving actions for the selector and fallback\n"
            "  - 'soft_veto_ids': list[str] optional tactical vetoes (ignored if they would empty the frontier)."
        ),
        "strategic_playbook.md": (
            "Markdown tactical & epistemic decision policy injected under `PLAYBOOK:` into action selection "
            "and speech generation. The player LLM sees its POV timeline, calibrated posteriors, common-knowledge "
            "group role, and the ranked undominated action frontier; write concrete, high-leverage decision rules "
            "translating posteriors and frontier trade-offs into proposals, votes, bets, orders, and target selection."
        ),
        "persuasion_framer.md": (
            "Markdown rhetoric & pragmatic framing policy injected ONLY on speech stages under `PERSUASION FRAMING:` "
            "(alongside CrediblePersuasionFramer's public-evidence brief). Core's fixed system prompt already enforces "
            "harness-scaffolding confidentiality, and canonarc's four verification pillars (DeterministicPOVLeakRule, "
            "ObserverInferenceProbeRule, LedgerFactConsistencyRule, CommitmentContinuityRule) gate or sanitize every draft."
        ),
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
    "FRONTIER_POLICY_PY",
    "GEN0_GENOME",
    "GEN0_SLOTS",
    "GENOME_SLOT_CONTRACTS",
    "GENOME_SLOT_NAMES",
    "HARNESS_ARCHITECTURE_OVERVIEW",
    "HarnessGenome",
    "LEAF_EVALUATOR_PY",
    "LIKELIHOOD_MODULATOR_PY",
    "PERSUASION_FRAMER_MD",
    "STRATEGIC_PLAYBOOK_MD",
]
