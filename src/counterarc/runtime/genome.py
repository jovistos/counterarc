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
    if payload["is_actor_pinned"]:
        return {"evidence_sharpness": 0.0, "strategic_bias": 1.0, "noise_blend": 0.0}
    rel = payload["actor_reliability"]
    t_rel = payload["table_reliability"]
    diag = clamp(max(payload["likelihood_spread"], payload["likelihood_tv_from_uniform"]), 0.0, 1.0)
    surprise = payload["table_surprise"] * t_rel
    habit = max(0.0, payload["consensus_excess"]) * rel
    echo = 0.18 if (payload["is_repeat_actor"] or payload["is_repeat_table"]) else 0.0
    sharpness = clamp(0.80 + 0.30 * diag + 0.35 * surprise - 0.20 * habit - echo, 0.25, 4.0)
    bias = clamp(1.0 + 0.40 * surprise - 0.25 * habit, 0.25, 4.0)
    noise = clamp(0.10 * (1.0 - rel) + 0.10 * (1.0 - diag) + 0.40 * echo, 0.0, 0.95)
    return {
        "evidence_sharpness": sharpness,
        "strategic_bias": bias,
        "noise_blend": noise,
        "mixture_decay": 0.0,
    }
'''

LEAF_EVALUATOR_PY = '''def score_nonterminal_leaf(payload):
    value = payload["value"]
    conf = payload["confidence"]
    sup_w = payload["support_weight"]
    risk = payload["risk"]
    conf_factor = 0.35 + 0.65 * conf
    risk_penalty = risk * (1.15 - 0.15 * conf)
    return value * conf_factor * sup_w - risk_penalty
'''

FRONTIER_POLICY_PY = '''def appraise_frontier(payload):
    actions = payload["actions"]
    uncertainty = clamp(0.5 * (payload["focal_entropy"] + payload["public_entropy"]), 0.0, 1.0)
    conservatism = lerp(0.75, 1.0, uncertainty)
    pessimism = 0.25 * conservatism
    scores = {}
    for action in actions:
        sig = lerp(action["unconditional_signal"], action["signal_lower"], pessimism)
        cont = lerp(action["continuation_value"], action["continuation_lower"], pessimism)
        scores[action["action_id"]] = sig + cont
    return {
        "credal_conservatism": conservatism,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": 1.0,
        "protect_top_priority": False,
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

HARNESS_ARCHITECTURE_OVERVIEW = """CounterArcAgent executes a 5-slot epistemic decision loop on top of CounterArc Core and canonarc.
Every evolved Python slot runs in the Core sandbox with an identical pure-math prelude injected into `__builtins__`:
`safe_float`, `clamp`, `num`, `saturate`, `signed_saturate`, and `lerp`. The same six implementations are exported by
`counterarc.core.sandbox` and shared by main-thread and worker-process slot execution.
1. likelihood_modulator.py modulates step-level Bayesian evidence tempering (`evidence_sharpness`, `strategic_bias`,
   `noise_blend`), prior-mixture decay (`mixture_decay` in [0.0, 0.50]), and optional scale-normalized per-label
   strategic tilts (`label_multipliers` in [0.10, 10.0]) in HeterogeneousBeliefTracker using Core-computed action
   telemetry (true frequencies, transitions, choice_count, intrinsic likelihood spread, prior-capacity-normalized
   entropies, actor/table reliability, table surprise, consensus excess, pinned-actor detection, label likelihoods,
   and actor prior). Core owns normalized L0/L1/L2 actor-mixture updates and automatically skips forced 1-choice
   observations.
2. leaf_evaluator.py scores guaranteed non-terminal, Core-normalized outcome branches in SpeculativeSignalingPlanner.
   Core short-circuits all terminal transitions to 0.0 and aggregates expected_risk and expected_confidence
   automatically; `support_weight = 2 * support / (1 + support)` anchors support=1 at 1.0 and saturates below 2.0.
3. frontier_policy.py parameterizes Core's credal-interval Pareto dominance shield (`credal_conservatism` in
   [0.0, 1.0], `dominance_epsilon` in [0.0, 10.0], `pareto_axes` subset of signal/continuation/safety requiring
   continuation, `terminal_safety_penalty` in [0.0, 2.0], `protect_top_priority` bool, per-action
   `priority_scores`, and optional `soft_veto_ids`). Core unconditionally removes catastrophic actions, enforces
   `"continuation"` as a Pareto axis, stores the terminal safety penalty on PlannedAction so safety coordinates
   match the operator, and resolves protection among undominated candidates.
4. strategic_playbook.md is injected under `PLAYBOOK:` into action selection (and speech framing) alongside POV
   timeline facts, calibrated posteriors, group coordination roles, and the ranked undominated action frontier.
5. persuasion_framer.md is injected ONLY on speech stages under `PERSUASION FRAMING:` (alongside
   CrediblePersuasionFramer's public-evidence brief and Core's fixed harness-confidentiality system prompt) before
   canonarc's four verification pillars gate or sanitize the utterance."""

GENOME_SLOT_CONTRACTS: Mapping[str, str] = MappingProxyType(
    {
        "likelihood_modulator.py": (
            "Pure function `modulate_observation(payload: dict) -> dict` (sandboxed: pure math only, no I/O; "
            "math prelude builtins: safe_float, clamp, num, saturate, signed_saturate, lerp).\n"
            "Core skips forced singleton actions (`choice_count <= 1`) automatically unless forced, and updates "
            "L0/L1/L2 actor mixtures using strictly normalized Bayesian evidences.\n"
            "Guaranteed `payload` keys:\n"
            "  - 'action': str, 'actor_id': str, 'observer_id': str\n"
            "  - 'space_kind': 'public' | 'focal' | 'group', 'is_self_actor': bool (True solely in focal space "
            "for the focal seat)\n"
            "  - 'choice_count': int (len of legal_actions; 0 if unspecified)\n"
            "  - 'actor_action_count': int (true prior count of this action by actor), 'actor_total_actions': int, "
            "'actor_action_share': float, 'is_novel_for_actor': bool\n"
            "  - 'table_action_count': int (cross-seat count), 'table_action_share': float\n"
            "  - 'last_actor_action': str | None, 'last_table_action': str | None, "
            "'is_repeat_actor': bool, 'is_repeat_table': bool\n"
            "  - 'likelihood_spread': float (max - min across labels), 'likelihood_tv_from_uniform': float\n"
            "  - 'labels': tuple[str] active label vocabulary, 'label_likelihoods': dict[str, float] active "
            "strategic (else public, else uniform) likelihoods floored by Core, 'actor_prior': dict[str, float] "
            "current actor marginal over labels\n"
            "  - 'actor_reliability': float = n/(n+3.0) in [0,1), 'table_reliability': float = N/(N+6.0) in [0,1)\n"
            "  - 'table_surprise': float = (1/max(1, choice_count)) - table_action_share (0.0 when no table "
            "history), 'consensus_excess': float = actor_action_share - table_action_share\n"
            "  - 'choice_freedom': float in [0,1), 'space_entropy': float in [0,1] (prior-capacity-normalized "
            "entropy), 'is_actor_pinned': bool\n"
            "  - 'domain_context': dict (canonical plugin stage/action metadata)\n"
            "Allowed return keys (unknown keys are rejected by SandboxValidator.validate_runtime; omitted keys "
            "use Core defaults and values are clamped to these exact bounds):\n"
            "  - 'evidence_sharpness': float in [0.0, 4.0] (default 1.0; <1 damps coerced/consensus moves, >1 sharpens costly tells)\n"
            "  - 'strategic_bias': float in [0.25, 4.0] (default 1.0; tilts L2 strategic vs L1 consensus component)\n"
            "  - 'noise_blend': float in [0.0, 0.95] (default 0.0; blends step likelihood toward uniform L0)\n"
            "  - 'mixture_decay': float in [0.0, 0.50] (default 0.0; decays actor mixture weights toward the normalized prior)\n"
            "  - 'label_multipliers': dict[str, float] with values in [0.10, 10.0] (default {}; per-label positive "
            "tilts of L2 strategic evidence, mean-normalized so uniform multipliers are an exact no-op)."
        ),
        "leaf_evaluator.py": (
            "Pure function `score_nonterminal_leaf(payload: dict) -> float` (sandboxed: pure math only, no I/O; "
            "math prelude builtins: safe_float, clamp, num, saturate, signed_saturate, lerp).\n"
            "Core short-circuits all terminal actions/branches to 0.0 before calling this slot and pre-normalizes "
            "all numeric inputs.\n"
            "Guaranteed `payload` keys:\n"
            "  - 'value': float, 'confidence': float in [0, 1], 'support': float >= 0, "
            "'support_weight': float = 2*support/(1+support) in [0, 2), 'risk': float >= 0\n"
            "  - 'outcome': str, 'branch_probability': float in [0, 1], 'action_id': str, 'focal_id': str\n"
            "  - 'domain_features': dict (plugin-specific leaf diagnostics, including conditional per-branch keys "
            "such as fail_probability)\n"
            "Return value: finite float continuation utility (Core clamps outliers to [-10.0, 10.0])."
        ),
        "frontier_policy.py": (
            "Pure function `appraise_frontier(payload: dict) -> dict` (sandboxed: pure math only, no I/O; "
            "math prelude builtins: safe_float, clamp, num, saturate, signed_saturate, lerp).\n"
            "Core unconditionally removes catastrophic actions BEFORE calling this slot, always includes "
            "'continuation' as a Pareto axis, and executes the exact credal-interval Pareto dominance operator "
            "AFTERWARD across the selected axes of (unconditional_signal, continuation_value, safety_value).\n"
            "Guaranteed `payload` keys:\n"
            "  - 'actions': list[dict] of non-catastrophic candidates, each with: 'action_id': str, "
            "'unconditional_signal': float, 'signal_lower': float, 'signal_upper': float, 'signal_width': float, "
            "'public_exposure': float, 'ally_bonus': float, 'commitment_breaches': int, "
            "'continuation_value': float, 'continuation_lower': float, 'continuation_upper': float, "
            "'continuation_width': float, 'credal_width': float, 'safety_value': float, 'total_value': float, "
            "'expected_risk': float, 'expected_confidence': float, 'terminal_transition': bool, "
            "'domain_features': dict\n"
            "  - 'focal_id': str, 'focal_entropy': float, 'public_entropy': float (prior-capacity-normalized "
            "entropies in [0, 1])\n"
            "Allowed return keys (unknown keys are rejected by SandboxValidator.validate_runtime; omitted keys "
            "use Core defaults and values are clamped to these exact bounds):\n"
            "  - 'credal_conservatism': float in [0.0, 1.0] (default 1.0; 1.0 uses full [lower, upper] credal bounds)\n"
            "  - 'dominance_epsilon': float in [0.0, 10.0] (default 0.0; margin required to declare strict dominance)\n"
            "  - 'pareto_axes': non-empty collection[str] (not str/bytes) subset of {signal, continuation, safety} "
            "that MUST include 'continuation' (default all three; Core also unions continuation defensively)\n"
            "  - 'terminal_safety_penalty': float in [0.0, 2.0] (default 1.0; stored on PlannedAction and applied "
            "to terminal transitions before the Pareto operator)\n"
            "  - 'protect_top_priority': bool (default False; protects the top undominated priority from soft vetoes)\n"
            "  - 'priority_scores': dict[str, float] with finite non-bool values ranking surviving actions for the "
            "selector and fallback\n"
            "  - 'soft_veto_ids': collection[str] (not str/bytes) optional tactical vetoes (ignored if they would "
            "empty the frontier)."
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
