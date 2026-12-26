"""Immutable genome container, declarative slot schemas, and reflective cases.

``SlotSpec`` replaces every hardcoded slot-name branch with a declarative
contract.  A schema owns the named slots, their entrypoints, allowed return
keys, numeric/sequence bounds, sample payloads, and seed content.  The sandbox
validates any Python slot generically from its ``SlotSpec``; no layer above
core needs to know a slot's filename.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

DEFAULT_REFLECTION_SLOT = "likelihood_modulator.py"


@dataclass(frozen=True)
class SlotSpec:
    """Declarative contract for one evolvable genome slot."""

    name: str
    kind: Literal["python", "markdown"]
    requires_communication: bool = False
    entrypoint: str | None = None
    return_kind: Literal["dict", "float", "text"] = "text"
    allowed_return_keys: frozenset[str] = frozenset()
    scalar_bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    int_bounds: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    map_value_bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    sequence_choices: Mapping[str, frozenset[str]] = field(default_factory=dict)
    required_sequence_items: Mapping[str, frozenset[str]] = field(default_factory=dict)
    bool_keys: frozenset[str] = frozenset()
    id_collection_keys: frozenset[str] = frozenset()
    contract_samples: tuple[Mapping[str, Any], ...] = ()
    contract_doc: str = ""
    seed_content: str = ""

    def __post_init__(self) -> None:
        clean_name = str(self.name).strip()
        if not clean_name:
            raise ValueError("slot name must be non-empty")
        if self.kind not in {"python", "markdown"}:
            raise ValueError(f"invalid slot kind {self.kind!r}")
        if self.kind == "python" and not self.entrypoint:
            raise ValueError(f"python slot {clean_name!r} requires an entrypoint")
        object.__setattr__(self, "name", clean_name)
        object.__setattr__(
            self, "allowed_return_keys", frozenset(str(key) for key in self.allowed_return_keys)
        )
        object.__setattr__(self, "bool_keys", frozenset(str(key) for key in self.bool_keys))
        object.__setattr__(
            self, "id_collection_keys", frozenset(str(key) for key in self.id_collection_keys)
        )
        object.__setattr__(
            self,
            "scalar_bounds",
            {str(k): (float(v[0]), float(v[1])) for k, v in dict(self.scalar_bounds).items()},
        )
        object.__setattr__(
            self,
            "int_bounds",
            {str(k): (int(v[0]), int(v[1])) for k, v in dict(self.int_bounds).items()},
        )
        object.__setattr__(
            self,
            "map_value_bounds",
            {str(k): (float(v[0]), float(v[1])) for k, v in dict(self.map_value_bounds).items()},
        )
        object.__setattr__(
            self,
            "sequence_choices",
            {
                str(k): frozenset(str(choice) for choice in value)
                for k, value in dict(self.sequence_choices).items()
            },
        )
        object.__setattr__(
            self,
            "required_sequence_items",
            {
                str(k): frozenset(str(item) for item in value)
                for k, value in dict(self.required_sequence_items).items()
            },
        )
        object.__setattr__(
            self,
            "contract_samples",
            tuple({str(k): v for k, v in dict(sample).items()} for sample in self.contract_samples),
        )

    @property
    def is_python(self) -> bool:
        return self.kind == "python"


@dataclass(frozen=True)
class GenomeSchema:
    """A complete, ordered set of evolvable slots."""

    slots: Mapping[str, SlotSpec]

    def __post_init__(self) -> None:
        clean = {str(key): value for key, value in dict(self.slots).items()}
        if not clean:
            raise ValueError("genome schema requires at least one slot")
        object.__setattr__(self, "slots", MappingProxyType(clean))

    def slot_names(self) -> tuple[str, ...]:
        return tuple(self.slots)

    def python_slots(self) -> tuple[SlotSpec, ...]:
        return tuple(spec for spec in self.slots.values() if spec.is_python)

    def communication_slots(self) -> tuple[SlotSpec, ...]:
        return tuple(spec for spec in self.slots.values() if spec.requires_communication)

    def expected_functions(self) -> dict[str, str]:
        return {
            spec.name: str(spec.entrypoint)
            for spec in self.slots.values()
            if spec.is_python and spec.entrypoint
        }

    def seed_slots(self) -> dict[str, str]:
        return {name: spec.seed_content for name, spec in self.slots.items()}

    def slot(self, name: str) -> SlotSpec:
        if name not in self.slots:
            raise KeyError(f"unknown genome slot {name!r}")
        return self.slots[name]

    def target_slots(
        self,
        *,
        requested: Sequence[str] | None = None,
        communication_enabled: bool = True,
    ) -> tuple[str, ...]:
        """Returns requested slots, gated by channel availability when unrequested."""
        if requested is not None:
            missing = [name for name in requested if name not in self.slots]
            if missing:
                raise KeyError(f"unknown target genome slots: {missing}")
            return tuple(str(name) for name in requested)
        return tuple(
            name
            for name, spec in self.slots.items()
            if communication_enabled or not spec.requires_communication
        )


@dataclass(frozen=True)
class HarnessGenome:
    """Immutable snapshot of the bounded evolvable artifacts."""

    genome_id: str
    generation: int = 0
    parent_ids: tuple[str, ...] = ()
    slots: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType(dict(GEN0_SLOTS))
    )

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


@dataclass(frozen=True)
class ReflectiveCase:
    """Compact, slot-targeted post-mortem case produced by the critic."""

    case_id: str
    target_slot: str
    category: str
    summary: str
    step: int = 0
    severity: float = 0.5
    evidence: tuple[str, ...] = ()
    metrics: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", tuple(str(item) for item in self.evidence))
        object.__setattr__(
            self,
            "metrics",
            {str(key): float(value) for key, value in dict(self.metrics).items()},
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "target_slot": self.target_slot,
            "category": self.category,
            "step": int(self.step),
            "severity": float(self.severity),
            "summary": self.summary,
            "evidence": list(self.evidence),
            "metrics": dict(self.metrics),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ReflectiveCase:
        return cls(
            case_id=str(payload.get("case_id", "case")),
            target_slot=str(payload.get("target_slot", DEFAULT_REFLECTION_SLOT)),
            category=str(payload.get("category", "general")),
            summary=str(payload.get("summary", "")),
            step=int(payload.get("step", 0)),
            severity=float(payload.get("severity", 0.5)),
            evidence=tuple(str(item) for item in payload.get("evidence", ()) or ()),
            metrics={str(key): float(value) for key, value in dict(payload.get("metrics", {})).items()},
            metadata=dict(payload.get("metadata", {})),
        )



LIKELIHOOD_MODULATOR_PY = '''PARAMS = {
    "echo_penalty": 0.18,
    "breach_boost_flag": 0.45,
    "breach_boost_rate": 0.25,
    "sharp_base": 0.80,
    "sharp_diag": 0.30,
    "sharp_surprise": 0.35,
    "sharp_habit": 0.20,
    "bias_base": 1.0,
    "bias_surprise": 0.40,
    "bias_breach": 0.35,
    "bias_habit": 0.25,
    "noise_rel": 0.10,
    "noise_diag": 0.10,
    "noise_echo": 0.40,
    "decay_breach": 0.20,
}

PARAM_BOUNDS = {
    "echo_penalty": (0.0, 1.0),
    "breach_boost_flag": (0.0, 2.0),
    "breach_boost_rate": (0.0, 2.0),
    "sharp_base": (0.25, 2.5),
    "sharp_diag": (0.0, 2.0),
    "sharp_surprise": (0.0, 2.0),
    "sharp_habit": (0.0, 2.0),
    "bias_base": (0.25, 3.0),
    "bias_surprise": (0.0, 2.0),
    "bias_breach": (0.0, 2.0),
    "bias_habit": (0.0, 2.0),
    "noise_rel": (0.0, 0.5),
    "noise_diag": (0.0, 0.5),
    "noise_echo": (0.0, 0.9),
    "decay_breach": (0.0, 0.5),
}

def modulate_observation(payload):
    if payload["is_actor_pinned"]:
        return {"evidence_sharpness": 0.0, "strategic_bias": 1.0, "noise_blend": 0.0}
    rel = payload["actor_reliability"]
    t_rel = payload["table_reliability"]
    diag = clamp(max(payload["likelihood_spread"], payload["likelihood_tv_from_uniform"]), 0.0, 1.0)
    surprise = payload["table_surprise"] * t_rel
    habit = max(0.0, payload["consensus_excess"]) * rel
    echo = PARAMS["echo_penalty"] if (payload["is_repeat_actor"] or payload["is_repeat_table"]) else 0.0
    breach_boost = PARAMS["breach_boost_flag"] if payload["broke_recent_commitment"] else PARAMS["breach_boost_rate"] * payload["actor_breach_rate"]
    sharpness = clamp(PARAMS["sharp_base"] + PARAMS["sharp_diag"] * diag + PARAMS["sharp_surprise"] * surprise + breach_boost - PARAMS["sharp_habit"] * habit - echo, 0.25, 4.0)
    bias = clamp(PARAMS["bias_base"] + PARAMS["bias_surprise"] * surprise + PARAMS["bias_breach"] * breach_boost - PARAMS["bias_habit"] * habit, 0.25, 4.0)
    noise = clamp(PARAMS["noise_rel"] * (1.0 - rel) + PARAMS["noise_diag"] * (1.0 - diag) + PARAMS["noise_echo"] * echo, 0.0, 0.95)
    return {
        "evidence_sharpness": sharpness,
        "strategic_bias": bias,
        "noise_blend": noise,
        "mixture_decay": clamp(PARAMS["decay_breach"] * breach_boost, 0.0, 0.50),
    }
'''

LEAF_EVALUATOR_PY = '''PARAMS = {
    "conf_base": 0.35,
    "conf_slope": 0.65,
    "risk_base": 1.15,
    "risk_conf_relief": 0.15,
}

PARAM_BOUNDS = {
    "conf_base": (0.0, 1.0),
    "conf_slope": (0.0, 2.0),
    "risk_base": (0.0, 3.0),
    "risk_conf_relief": (0.0, 1.0),
}

def score_nonterminal_leaf(payload):
    value = payload["value"]
    conf = payload["confidence"]
    sup_w = payload["support_weight"]
    risk = payload["risk"]
    conf_factor = PARAMS["conf_base"] + PARAMS["conf_slope"] * conf
    risk_penalty = risk * (PARAMS["risk_base"] - PARAMS["risk_conf_relief"] * conf)
    return value * conf_factor * sup_w - risk_penalty
'''

FRONTIER_POLICY_PY = '''PARAMS = {
    "conservatism_low": 0.75,
    "conservatism_high": 1.0,
    "pessimism_scale": 0.25,
    "dominance_epsilon": 0.0,
    "terminal_safety_penalty": 1.0,
}

PARAM_BOUNDS = {
    "conservatism_low": (0.0, 1.0),
    "conservatism_high": (0.0, 1.0),
    "pessimism_scale": (0.0, 1.0),
    "dominance_epsilon": (0.0, 2.0),
    "terminal_safety_penalty": (0.0, 2.0),
}

def appraise_frontier(payload):
    actions = payload["actions"]
    uncertainty = clamp(0.5 * (payload["focal_entropy"] + payload["public_entropy"]), 0.0, 1.0)
    conservatism = lerp(PARAMS["conservatism_low"], PARAMS["conservatism_high"], uncertainty)
    pessimism = PARAMS["pessimism_scale"] * conservatism
    scores = {}
    for action in actions:
        sig = lerp(action["unconditional_signal"], action["signal_lower"], pessimism)
        cont = lerp(action["continuation_value"], action["continuation_lower"], pessimism)
        scores[action["action_id"]] = sig + cont
    return {
        "credal_conservatism": conservatism,
        "dominance_epsilon": PARAMS["dominance_epsilon"],
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": PARAMS["terminal_safety_penalty"],
        "protect_top_priority": False,
        "priority_scores": scores,
        "soft_veto_ids": [],
    }
'''

DISCOURSE_POLICY_PY = '''PARAMS = {
    "plaus_base": 0.55,
    "plaus_div": 0.25,
    "plaus_a_ent": 0.15,
    "plaus_f_cert": 0.15,
    "assert_base": 0.70,
    "assert_div": 0.35,
    "assert_f_ent": 0.25,
    "density_base": 0.65,
    "density_div": 0.30,
    "density_a_cert": 0.20,
    "budget_base": 2.0,
    "budget_breach": 1.5,
    "budget_div": 1.0,
    "budget_f_ent": 0.8,
    "shift_pen_base": 0.40,
    "shift_pen_div": 0.80,
}

PARAM_BOUNDS = {
    "plaus_base": (0.0, 1.0),
    "plaus_div": (-1.0, 1.0),
    "plaus_a_ent": (-1.0, 1.0),
    "plaus_f_cert": (-1.0, 1.0),
    "assert_base": (0.0, 1.0),
    "assert_div": (-1.0, 1.0),
    "assert_f_ent": (-1.0, 1.0),
    "density_base": (0.0, 1.0),
    "density_div": (-1.0, 1.0),
    "density_a_cert": (-1.0, 1.0),
    "budget_base": (0.0, 4.0),
    "budget_breach": (0.0, 4.0),
    "budget_div": (0.0, 4.0),
    "budget_f_ent": (0.0, 4.0),
    "shift_pen_base": (0.0, 2.0),
    "shift_pen_div": (0.0, 2.0),
}

def appraise_discourse(payload):
    div = clamp(payload["focal_audience_divergence"], 0.0, 1.0)
    f_ent = clamp(payload["focal_entropy"], 0.0, 1.0)
    a_ent = clamp(payload["audience_entropy"], 0.0, 1.0)
    breach = clamp(payload["listener_breach_rate"], 0.0, 1.0)
    plaus_w = clamp(PARAMS["plaus_base"] + PARAMS["plaus_div"] * div + PARAMS["plaus_a_ent"] * a_ent - PARAMS["plaus_f_cert"] * (1.0 - f_ent), 0.0, 1.0)
    assertiveness = clamp(PARAMS["assert_base"] - PARAMS["assert_div"] * div - PARAMS["assert_f_ent"] * f_ent, 0.0, 1.0)
    density = clamp(PARAMS["density_base"] - PARAMS["density_div"] * div + PARAMS["density_a_cert"] * (1.0 - a_ent), 0.0, 1.0)
    raw_budget = PARAMS["budget_base"] - PARAMS["budget_breach"] * breach - PARAMS["budget_div"] * div - PARAMS["budget_f_ent"] * f_ent
    budget = int(round(clamp(raw_budget, 0.0, 4.0)))
    shift_pen = clamp(PARAMS["shift_pen_base"] + PARAMS["shift_pen_div"] * div, 0.0, 2.0)
    scores = {}
    for goal in payload["goals"]:
        if goal["undominated"]:
            scores[goal["goal_id"]] = lerp(goal["focal_utility"], goal["public_plausibility"], plaus_w)
    return {
        "plausibility_weight": plaus_w,
        "goal_priority_scores": scores,
        "assertiveness": assertiveness,
        "information_density": density,
        "commitment_budget": budget,
        "observer_shift_penalty": shift_pen,
    }
'''

STRATEGIC_PLAYBOOK_MD = """# Strategic playbook (Generation 0)

- Track what the public record can explain. An action that looks surprising
  under the public record is informative; an action that echoes the current
  public consensus is weak evidence.
- Separate what is true from what is publicly defensible. Prefer plans that
  improve the public explanation without exposing private knowledge.
- When several partners share a common-knowledge group, follow the symmetry
  coordinator's quota or partition directive instead of copying one another.
- Treat terminal transitions as having zero continuation value. Do not spend
  credibility on a move whose future branch ends immediately.
- Treat broken opponent commitments as costly tells: when an actor promised or
  denied something and then acted against it, sharpen the likelihood of the
  hypotheses those promises were meant to cover.
- Report calibrated posteriors. A strong accusation needs evidence that
  discriminates between hypotheses, not repetition of a public bloc.
"""

PERSUASION_FRAMER_MD = """# Credible persuasion framing (Generation 0)

- Lead with the public fact an observer can check, then state the inference.
- Argue for the focal goal whose premises are most plausible under the public
  record, not merely the goal with the highest private utility.
- Obey the posture directives computed by `discourse_policy.py`: scale
  assertiveness down and evidence density up when the focal audience diverges
  from the private belief, and keep the number of simultaneous commitments
  within the computed commitment budget.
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
        "discourse_policy.py": DISCOURSE_POLICY_PY,
        "strategic_playbook.md": STRATEGIC_PLAYBOOK_MD,
        "persuasion_framer.md": PERSUASION_FRAMER_MD,
    }
)

_LIKELIHOOD_SAMPLES = (
    {
        "action": "propose:0,1",
        "actor_id": "p0",
        "observer_id": "p1",
        "space_kind": "focal",
        "is_self_actor": False,
        "choice_count": 3,
        "actor_action_count": 0,
        "actor_total_actions": 0,
        "actor_action_share": 0.0,
        "is_novel_for_actor": True,
        "table_action_count": 0,
        "table_action_share": 0.0,
        "last_actor_action": None,
        "last_table_action": None,
        "likelihood_spread": 0.40,
        "likelihood_tv_from_uniform": 0.20,
        "labels": ["alpha", "beta"],
        "label_likelihoods": {"alpha": 0.70, "beta": 0.30},
        "actor_prior": {"alpha": 0.5, "beta": 0.5},
        "actor_reliability": 0.0,
        "table_reliability": 0.0,
        "is_repeat_actor": False,
        "is_repeat_table": False,
        "expected_action_likelihood": 0.5,
        "prior_plausibility": 0.5 / 0.7,
        "prior_surprise": 1.0 - (0.5 / 0.7),
        "actor_frequency_excess": 0.0,
        "table_surprise": 1.0 - (0.5 / 0.7),
        "consensus_excess": 0.0,
        "choice_freedom": 0.4,
        "space_entropy": 0.85,
        "is_actor_pinned": False,
        "actor_breach_count": 0,
        "actor_breach_rate": 0.0,
        "broke_recent_commitment": False,
        "domain_context": {"round": 0},
    },
    {
        "action": "approve",
        "actor_id": "p0",
        "observer_id": "p1",
        "space_kind": "public",
        "is_self_actor": False,
        "choice_count": 3,
        "actor_action_count": 4,
        "actor_total_actions": 5,
        "actor_action_share": 0.8,
        "is_novel_for_actor": False,
        "table_action_count": 6,
        "table_action_share": 0.75,
        "last_actor_action": "approve",
        "last_table_action": "reject",
        "likelihood_spread": 0.04,
        "likelihood_tv_from_uniform": 0.02,
        "labels": ["alpha", "beta"],
        "label_likelihoods": {"alpha": 0.52, "beta": 0.48},
        "actor_prior": {"alpha": 0.6, "beta": 0.4},
        "actor_reliability": 0.625,
        "table_reliability": 0.5714285714285714,
        "is_repeat_actor": True,
        "is_repeat_table": False,
        "expected_action_likelihood": 0.504,
        "prior_plausibility": 0.504 / 0.52,
        "prior_surprise": 1.0 - (0.504 / 0.52),
        "actor_frequency_excess": 0.8 - 0.504,
        "table_surprise": (1.0 - 0.5 * (8.0 / 14.0)) * (1.0 - (0.504 / 0.52))
        + (0.5 * (8.0 / 14.0)) * ((1.0 / 3.0) - 0.75),
        "consensus_excess": 0.05,
        "choice_freedom": 0.4,
        "space_entropy": 0.62,
        "is_actor_pinned": False,
        "actor_breach_count": 2,
        "actor_breach_rate": 0.4,
        "broke_recent_commitment": True,
        "domain_context": {"round": 2},
    },
    {
        "action": "call",
        "actor_id": "p0",
        "observer_id": "p0",
        "space_kind": "focal",
        "is_self_actor": True,
        "choice_count": 2,
        "actor_action_count": 1,
        "actor_total_actions": 2,
        "actor_action_share": 0.5,
        "is_novel_for_actor": False,
        "table_action_count": 3,
        "table_action_share": 0.6,
        "last_actor_action": "call",
        "last_table_action": "call",
        "likelihood_spread": 0.70,
        "likelihood_tv_from_uniform": 0.35,
        "labels": ["alpha", "beta"],
        "label_likelihoods": {"alpha": 0.85, "beta": 0.15},
        "actor_prior": {"alpha": 1.0, "beta": 0.0},
        "actor_reliability": 0.4,
        "table_reliability": 0.45454545454545453,
        "is_repeat_actor": True,
        "is_repeat_table": True,
        "expected_action_likelihood": 0.85,
        "prior_plausibility": 1.0,
        "prior_surprise": 0.0,
        "actor_frequency_excess": 0.5 - 0.85,
        "table_surprise": (0.5 * (5.0 / 11.0)) * (0.5 - 0.6),
        "consensus_excess": -0.1,
        "choice_freedom": 0.25,
        "space_entropy": 0.0,
        "is_actor_pinned": True,
        "actor_breach_count": 1,
        "actor_breach_rate": 0.5,
        "broke_recent_commitment": False,
        "domain_context": {"round": 3},
    },
)

_LEAF_SAMPLES = (
    {
        "value": 0.85,
        "confidence": 0.9,
        "support": 1.0,
        "support_weight": 1.0,
        "risk": 0.1,
        "outcome": "continue",
        "branch_probability": 0.6,
        "expected_info_gain": 0.0,
        "action_id": "call",
        "focal_id": "p0",
        "domain_features": {"round": 1},
    },
    {
        "value": 0.4,
        "confidence": 0.35,
        "support": 0.5,
        "support_weight": 0.6667,
        "risk": 0.75,
        "outcome": "contested",
        "branch_probability": 0.4,
        "expected_info_gain": 0.0,
        "action_id": "raise",
        "focal_id": "p0",
        "domain_features": {},
    },
)

_FRONTIER_SAMPLE = {
    "actions": [
        {
            "action_id": "act_strong",
            "unconditional_signal": -0.05,
            "signal_lower": -0.10,
            "signal_upper": 0.0,
            "signal_width": 0.10,
            "public_exposure": 0.05,
            "ally_bonus": 0.02,
            "commitment_breaches": 0,
            "continuation_value": 0.75,
            "continuation_lower": 0.65,
            "continuation_upper": 0.85,
            "continuation_width": 0.20,
            "credal_width": 0.30,
            "safety_value": -0.10,
            "total_value": 0.70,
            "expected_risk": 0.10,
            "expected_confidence": 0.90,
            "expected_info_gain": 0.0,
            "terminal_transition": False,
            "domain_features": {"round": 1},
        },
        {
            "action_id": "act_mid",
            "unconditional_signal": -0.02,
            "signal_lower": -0.04,
            "signal_upper": 0.0,
            "signal_width": 0.04,
            "public_exposure": 0.02,
            "ally_bonus": 0.0,
            "commitment_breaches": 0,
            "continuation_value": 0.50,
            "continuation_lower": 0.40,
            "continuation_upper": 0.60,
            "continuation_width": 0.20,
            "credal_width": 0.24,
            "safety_value": -0.20,
            "total_value": 0.48,
            "expected_risk": 0.20,
            "expected_confidence": 0.80,
            "expected_info_gain": 0.0,
            "terminal_transition": False,
            "domain_features": {"round": 1},
        },
    ],
    "focal_id": "p0",
    "focal_entropy": 0.45,
    "public_entropy": 0.75,
}

_DISCOURSE_SAMPLE = {
    "focal_audience_divergence": 0.35,
    "focal_entropy": 0.55,
    "audience_entropy": 0.70,
    "listener_breach_rate": 0.10,
    "speaker_id": "p0",
    "channel_id": "discussion",
    "channel_scope": "public",
    "recipients": [],
    "listener_reliability": 0.90,
    "undominated_action_count": 2,
    "top_action_credal_width": 0.30,
    "domain_context": {"phase": "discussion", "round": 1},
    "goals": [
        {
            "goal_id": "goal_a",
            "undominated": True,
            "focal_utility": 0.8,
            "public_plausibility": 0.6,
        },
        {
            "goal_id": "goal_b",
            "undominated": False,
            "focal_utility": 0.4,
            "public_plausibility": 0.9,
        },
    ],
}

LIKELIHOOD_CONTRACT_DOC = """Pure function `modulate_observation(payload: dict) -> dict` (sandboxed: pure math only; math prelude: safe_float, clamp, num, saturate, signed_saturate, lerp).
Core skips forced singleton actions (`choice_count <= 1`) automatically unless forced, and updates L0/L1/L2 actor mixtures using strictly normalized Bayesian evidences.
Guaranteed payload keys: action, actor_id, observer_id, space_kind, is_self_actor, choice_count, actor_action_count, actor_total_actions, actor_action_share, is_novel_for_actor, table_action_count, table_action_share, last_actor_action, last_table_action, is_repeat_actor, is_repeat_table, likelihood_spread, likelihood_tv_from_uniform, labels, label_likelihoods, actor_prior, actor_reliability, table_reliability, expected_action_likelihood, prior_plausibility, prior_surprise, actor_frequency_excess, table_surprise, consensus_excess, choice_freedom, space_entropy, is_actor_pinned, actor_breach_count, actor_breach_rate, broke_recent_commitment, domain_context.
Allowed return keys: evidence_sharpness [0,4], strategic_bias [0.25,4], noise_blend [0,0.95], mixture_decay [0,0.5], label_multipliers str -> [0.1,10]."""

LEAF_CONTRACT_DOC = """Pure function `score_nonterminal_leaf(payload: dict) -> float`.
Core bypasses this slot for terminal actions/branches (folding their declared `terminal_utility`, or 0.0 if omitted, along with terminal `risk` and `confidence` directly). Guaranteed keys: value, confidence, support, support_weight = 2*support/(1+support), risk, outcome, branch_probability, expected_info_gain, action_id, focal_id, domain_features. Return a finite float continuation utility (Core clamps to [-10, 10])."""

FRONTIER_CONTRACT_DOC = """Pure function `appraise_frontier(payload: dict) -> dict`.
Core removes catastrophic actions before calling this slot, always includes `continuation` as a Pareto axis, and applies the exact credal-interval dominance operator afterwards. Guaranteed keys: actions (list with action_id, unconditional_signal, signal_lower, signal_upper, signal_width, public_exposure, ally_bonus, commitment_breaches, continuation_value, continuation_lower, continuation_upper, continuation_width, credal_width, safety_value, total_value, expected_risk, expected_confidence, expected_info_gain, terminal_transition, domain_features), focal_id, focal_entropy, public_entropy.
Returns: credal_conservatism [0,1], dominance_epsilon [0,10], pareto_axes subset of signal/continuation/safety/exploration including continuation, terminal_safety_penalty [0,2], protect_top_priority bool, priority_scores dict, soft_veto_ids list."""

DISCOURSE_CONTRACT_DOC = """Pure function `appraise_discourse(payload: dict) -> dict`.
Core supplies focal_audience_divergence [0,1], focal_entropy [0,1], audience_entropy [0,1], listener_breach_rate [0,1], speaker_id, channel_id, channel_scope, recipients (list[str]), listener_reliability [0,1], undominated_action_count (int), top_action_credal_width (float), domain_context (dict), and goals (list with goal_id, undominated, focal_utility, public_plausibility). On bilateral group channels listener_breach_rate and listener_reliability describe only the channel recipients.
Returns: plausibility_weight [0,1], goal_priority_scores dict[str,float], assertiveness [0,1], information_density [0,1], commitment_budget int [0,4], observer_shift_penalty [0,2]."""

DEFAULT_COGNITIVE_SCHEMA = GenomeSchema(
    slots={
        "likelihood_modulator.py": SlotSpec(
            name="likelihood_modulator.py",
            kind="python",
            requires_communication=False,
            entrypoint="modulate_observation",
            return_kind="dict",
            allowed_return_keys=frozenset(
                {
                    "evidence_sharpness",
                    "strategic_bias",
                    "noise_blend",
                    "mixture_decay",
                    "label_multipliers",
                }
            ),
            scalar_bounds={
                "evidence_sharpness": (0.0, 4.0),
                "strategic_bias": (0.25, 4.0),
                "noise_blend": (0.0, 0.95),
                "mixture_decay": (0.0, 0.50),
            },
            map_value_bounds={"label_multipliers": (0.10, 10.0)},
            contract_samples=_LIKELIHOOD_SAMPLES,
            contract_doc=LIKELIHOOD_CONTRACT_DOC,
            seed_content=LIKELIHOOD_MODULATOR_PY,
        ),
        "leaf_evaluator.py": SlotSpec(
            name="leaf_evaluator.py",
            kind="python",
            requires_communication=False,
            entrypoint="score_nonterminal_leaf",
            return_kind="float",
            contract_samples=_LEAF_SAMPLES,
            contract_doc=LEAF_CONTRACT_DOC,
            seed_content=LEAF_EVALUATOR_PY,
        ),
        "frontier_policy.py": SlotSpec(
            name="frontier_policy.py",
            kind="python",
            requires_communication=False,
            entrypoint="appraise_frontier",
            return_kind="dict",
            allowed_return_keys=frozenset(
                {
                    "credal_conservatism",
                    "dominance_epsilon",
                    "pareto_axes",
                    "terminal_safety_penalty",
                    "protect_top_priority",
                    "priority_scores",
                    "soft_veto_ids",
                }
            ),
            scalar_bounds={
                "credal_conservatism": (0.0, 1.0),
                "dominance_epsilon": (0.0, 10.0),
                "terminal_safety_penalty": (0.0, 2.0),
            },
            sequence_choices={
                "pareto_axes": frozenset({"signal", "continuation", "safety", "exploration"}),
            },
            required_sequence_items={
                "pareto_axes": frozenset({"continuation"}),
            },
            map_value_bounds={"priority_scores": (-1e9, 1e9)},
            bool_keys=frozenset({"protect_top_priority"}),
            id_collection_keys=frozenset({"soft_veto_ids"}),
            contract_samples=(_FRONTIER_SAMPLE,),
            contract_doc=FRONTIER_CONTRACT_DOC,
            seed_content=FRONTIER_POLICY_PY,
        ),
        "discourse_policy.py": SlotSpec(
            name="discourse_policy.py",
            kind="python",
            requires_communication=True,
            entrypoint="appraise_discourse",
            return_kind="dict",
            allowed_return_keys=frozenset(
                {
                    "plausibility_weight",
                    "goal_priority_scores",
                    "assertiveness",
                    "information_density",
                    "commitment_budget",
                    "observer_shift_penalty",
                }
            ),
            scalar_bounds={
                "plausibility_weight": (0.0, 1.0),
                "assertiveness": (0.0, 1.0),
                "information_density": (0.0, 1.0),
                "observer_shift_penalty": (0.0, 2.0),
            },
            int_bounds={"commitment_budget": (0, 4)},
            map_value_bounds={"goal_priority_scores": (-1e9, 1e9)},
            contract_samples=(_DISCOURSE_SAMPLE,),
            contract_doc=DISCOURSE_CONTRACT_DOC,
            seed_content=DISCOURSE_POLICY_PY,
        ),
        "strategic_playbook.md": SlotSpec(
            name="strategic_playbook.md",
            kind="markdown",
            requires_communication=False,
            return_kind="text",
            contract_doc=(
                "Markdown tactical decision policy injected under PLAYBOOK: into action selection "
                "and speech framing. The player sees its POV timeline, calibrated posteriors, "
                "symmetry-coordinator role/directive, and the ranked undominated action frontier."
            ),
            seed_content=STRATEGIC_PLAYBOOK_MD,
        ),
        "persuasion_framer.md": SlotSpec(
            name="persuasion_framer.md",
            kind="markdown",
            requires_communication=True,
            return_kind="text",
            contract_doc=(
                "Markdown rhetorical framing policy injected ONLY on communication stages under "
                "PERSUASION FRAMING:, alongside CrediblePersuasionFramer's evidence brief and the "
                "discourse posture directives computed by discourse_policy.py."
            ),
            seed_content=PERSUASION_FRAMER_MD,
        ),
    }
)

GENOME_SLOT_NAMES: tuple[str, ...] = DEFAULT_COGNITIVE_SCHEMA.slot_names()
GENOME_SLOT_CONTRACTS: Mapping[str, str] = MappingProxyType(
    {spec.name: spec.contract_doc for spec in DEFAULT_COGNITIVE_SCHEMA.slots.values()}
)

HARNESS_ARCHITECTURE_OVERVIEW = """CounterArcAgent executes a 6-slot epistemic decision loop on top of CounterArc Core and canonarc.
Every evolved Python slot runs in the Core sandbox with an identical pure-math prelude (`safe_float`, `clamp`, `num`, `saturate`, `signed_saturate`, `lerp`).
1. likelihood_modulator.py modulates step-level Bayesian evidence tempering (`evidence_sharpness`, `strategic_bias`, `noise_blend`), prior-mixture decay, and scale-normalized per-label tilts in HeterogeneousBeliefTracker. Core computes action telemetry including P1 opponent commitment-breach counts/rates and passes them in every payload.
2. leaf_evaluator.py scores Core-normalized, guaranteed non-terminal outcome branches in SpeculativeSignalingPlanner. Core bypasses this slot for terminal actions/branches—folding their declared terminal_utility (default 0.0) directly—and aggregates expected risk/confidence automatically.
3. frontier_policy.py parameterizes Core's credal-interval Pareto dominance shield (`credal_conservatism`, `dominance_epsilon`, `pareto_axes` subset of `signal`/`continuation`/`safety`/`exploration` including mandatory `continuation`, `terminal_safety_penalty`, `protect_top_priority`, per-action `priority_scores`, and non-emptying `soft_veto_ids`).
4. discourse_policy.py appraises the rhetorical posture on communication stages from focal-vs-audience belief divergence, entropies, listener breach rates, and focal goal options. It returns plausibility weight, goal priorities, assertiveness, evidence density, a commitment budget, and an observer-shift penalty.
5. strategic_playbook.md is injected under PLAYBOOK: into action selection and speech framing alongside POV timeline facts, calibrated posteriors, symmetry-coordinator roles, and the ranked undominated action frontier.
6. persuasion_framer.md is injected ONLY on communication stages under PERSUASION FRAMING: alongside the credible-persuasion brief and the computed discourse posture. The two communication slots are automatically gated off on games whose decks expose no communication channel."""

GEN0_GENOME = HarnessGenome(
    genome_id="gen0-counterarc",
    generation=0,
    parent_ids=(),
    slots=GEN0_SLOTS,
)

__all__ = [
    "DEFAULT_COGNITIVE_SCHEMA",
    "DEFAULT_REFLECTION_SLOT",
    "DISCOURSE_POLICY_PY",
    "FRONTIER_POLICY_PY",
    "GEN0_GENOME",
    "GEN0_SLOTS",
    "GENOME_SLOT_CONTRACTS",
    "GENOME_SLOT_NAMES",
    "GenomeSchema",
    "HARNESS_ARCHITECTURE_OVERVIEW",
    "HarnessGenome",
    "ReflectiveCase",
    "LEAF_EVALUATOR_PY",
    "LIKELIHOOD_MODULATOR_PY",
    "PERSUASION_FRAMER_MD",
    "STRATEGIC_PLAYBOOK_MD",
    "SlotSpec",
]
