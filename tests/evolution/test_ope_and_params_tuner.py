from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from canonarc import World
from canonarc.tom import ConstraintSpace

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.cli import build_parser
from counterarc.core.bayesian import label_space_tempered_update
from counterarc.core.calibration import multiclass_brier_and_logloss
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
)
from counterarc.core.genome import HarnessGenome
from counterarc.core.llm import LLMClient
from counterarc.core.pareto import ShieldCandidate, credal_pareto_shield
from counterarc.core.sandbox import SandboxedSlotRunner, extract_slot_params
from counterarc.optimizers.local_pareto import (
    LocalParetoBackend,
)
from counterarc.optimizers.offline_ope import (
    OfflineTraceEvaluator,
    ReplayBeliefStep,
    ReplayFrontierRecord,
)
from counterarc.optimizers.params_tuner import ParamsTuner, promote_params_elites
from counterarc.optimizers.protocol import (
    OptimizationConfig,
)
from counterarc.runtime.planner.signaling import (
    PlannedAction,
    SpeculativeSignalingPlanner,
)
from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from counterarc.runtime.tom import HeterogeneousBeliefTracker
from counterarc.suite.evaluator import MatchEvaluator
from counterarc.suite.registry import PluginRegistry


def test_offline_ope_and_params_tuner_promote_elites() -> None:
    bank = {
        "likelihood_modulator.py": [
            {
                "actor_id": "bob",
                "payload": {
                    "action": "vote_a",
                    "actor_id": "bob",
                    "observer_id": "alice",
                    "space_kind": "focal",
                    "is_self_actor": False,
                    "choice_count": 2,
                    "actor_action_count": 0,
                    "actor_total_actions": 1,
                    "actor_action_share": 0.0,
                    "is_novel_for_actor": True,
                    "table_action_count": 0,
                    "table_action_share": 0.0,
                    "likelihood_spread": 0.6,
                    "likelihood_tv_from_uniform": 0.3,
                    "labels": ["l1", "l2"],
                    "label_likelihoods": {"l1": 0.8, "l2": 0.2},
                    "actor_prior": {"l1": 0.5, "l2": 0.5},
                    "actor_reliability": 0.3,
                    "table_reliability": 0.2,
                    "is_repeat_actor": False,
                    "is_repeat_table": False,
                    "table_surprise": 0.25,
                    "consensus_excess": 0.1,
                    "choice_freedom": 0.5,
                    "space_entropy": 0.8,
                    "is_actor_pinned": False,
                    "actor_breach_count": 0,
                    "actor_breach_rate": 0.0,
                    "broke_recent_commitment": False,
                    "domain_context": {},
                },
                "labels": ["l1", "l2"],
                "label_likelihoods": {"l1": 0.8, "l2": 0.2},
                "true_label": "l1",
                "legal_action_count": 2,
                "step": 1,
                "prior_before": {"l1": 0.5, "l2": 0.5},
            }
        ],
        "leaf_evaluator.py": [
            {
                "payload": {
                    "value": 0.9,
                    "confidence": 0.8,
                    "support": 1.0,
                    "support_weight": 1.0,
                    "risk": 0.1,
                    "terminal": False,
                    "domain_features": {},
                },
                "realized_utility": 1.0,
            },
            {
                "payload": {
                    "value": 0.1,
                    "confidence": 0.8,
                    "support": 1.0,
                    "support_weight": 1.0,
                    "risk": 0.8,
                    "terminal": False,
                    "domain_features": {},
                },
                "realized_utility": 0.0,
            },
        ],
        "frontier_policy.py": [
            {
                "payload": {"actions": [], "focal_entropy": 0.5, "public_entropy": 0.5},
                "chosen_action_id": "a1",
                "best_action_id": "a1",
                "realized_utility": 1.0,
            }
        ],
    }
    ope = OfflineTraceEvaluator.from_payload_bank(bank, schema=DEFAULT_COGNITIVE_SCHEMA)
    base_score = ope.evaluate(GEN0_GENOME)
    assert base_score.valid
    assert base_score.belief_steps_replayed == 1
    assert base_score.leaf_records_replayed == 2
    assert base_score.frontier_records_replayed == 1
    assert 0.0 <= base_score.brier_score <= 1.0
    assert base_score.q_ranking_score >= 0.5

    tuner = ParamsTuner(schema=DEFAULT_COGNITIVE_SCHEMA, seed=42)
    tuned = tuner.tune(
        GEN0_GENOME,
        ope,
        target_slots=("likelihood_modulator.py", "leaf_evaluator.py"),
        lhs_samples=6,
        cma_generations=2,
        population_size=4,
        top_k=3,
    )
    assert tuned.dimensions > 0
    assert 1 <= len(tuned.elites) <= 3
    assert tuned.valid_count >= 1
    # Verify bounds preserved on every elite.
    for elite in tuned.elites:
        for slot in ("likelihood_modulator.py", "leaf_evaluator.py"):
            extracted = extract_slot_params(elite.genome.slots[slot])
            assert extracted is not None
            params, bounds = extracted
            for k, v in params.items():
                lo, hi = bounds[k]
                assert lo - 1e-9 <= v <= hi + 1e-9

    winner = promote_params_elites(tuned, lambda g: ope.evaluate(g).combined_score)
    assert winner is not None

def test_bug4_frontier_ope_gradient_active_slots_and_params_tuner_wiring(tmp_path: Path) -> None:
    package = PluginRegistry().get("avalon")
    presets = package.default_presets(2, 0)
    archive = TraceArchive(tmp_path)
    suite = MatchEvaluator(package, client=LLMClient(provider="stub"), archive=archive, seed=0)
    suite.evaluate_batch(GEN0_GENOME, presets)
    bank = archive.read_payload_bank()

    # Check active_slots excludes discourse_policy.py (zero OPE records).
    ope = OfflineTraceEvaluator.from_payload_bank(bank, schema=DEFAULT_COGNITIVE_SCHEMA)
    active = ope.active_slots()
    assert "discourse_policy.py" not in active
    assert "frontier_policy.py" in active

    # Synthetic frontier record with credal spread where pessimism changes priority ranking.
    frontier_only = OfflineTraceEvaluator.from_payload_bank(
        {
            "frontier_policy.py": [
                {
                    "payload": {
                        "actions": [
                            {
                                "action_id": "safe",
                                "unconditional_signal": 0.0,
                                "signal_lower": 0.0,
                                "signal_upper": 0.0,
                                "continuation_value": 0.6,
                                "continuation_lower": 0.55,
                                "continuation_upper": 0.65,
                                "expected_risk": 0.05,
                                "terminal_transition": False,
                            },
                            {
                                "action_id": "risky",
                                "unconditional_signal": 0.0,
                                "signal_lower": -0.9,
                                "signal_upper": 0.0,
                                "continuation_value": 0.7,
                                "continuation_lower": 0.0,
                                "continuation_upper": 0.8,
                                "expected_risk": 0.4,
                                "terminal_transition": False,
                            },
                        ],
                        "focal_entropy": 1.0,
                        "public_entropy": 1.0,
                    },
                    "chosen_action_id": "safe",
                    "best_action_id": "safe",
                    "realized_utility": 1.0,
                }
            ]
        },
        schema=DEFAULT_COGNITIVE_SCHEMA,
    )
    optimistic = GEN0_GENOME.with_slots(
        {
            "frontier_policy.py": GEN0_GENOME.slots["frontier_policy.py"].replace(
                '"pessimism_scale": 0.25', '"pessimism_scale": 0.0'
            )
        },
        genome_id="opt",
    )
    pessimistic = GEN0_GENOME.with_slots(
        {
            "frontier_policy.py": GEN0_GENOME.slots["frontier_policy.py"].replace(
                '"pessimism_scale": 0.25', '"pessimism_scale": 1.0'
            )
        },
        genome_id="pess",
    )
    s_opt = frontier_only.evaluate(optimistic)
    s_pess = frontier_only.evaluate(pessimistic)
    assert s_pess.q_ranking_score > s_opt.q_ranking_score

    # ParamsTuner skips inactive discourse_policy.py slot cleanly.
    tuner = ParamsTuner(schema=DEFAULT_COGNITIVE_SCHEMA, seed=7)
    res = tuner.tune(
        GEN0_GENOME,
        frontier_only,
        target_slots=("discourse_policy.py", "frontier_policy.py"),
        lhs_samples=4,
        cma_generations=1,
        top_k=2,
    )
    assert {c.slot for c in res.coordinates} == {"frontier_policy.py"}

    # CLI exposes --tune-params and --actor-concurrency.
    parser = build_parser()
    parsed = parser.parse_args(
        ["evolve", "--env", "avalon", "--tune-params", "--actor-concurrency", "4"]
    )
    assert parsed.tune_params is True
    assert parsed.actor_concurrency == 4

    # LocalParetoBackend can invoke ParamsTuner inner screen via params_tuner_fn.
    proposer = MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA)

    def _params_tuner_fn(
        parent_genome: HarnessGenome, slots: Sequence[str], generation: int
    ) -> HarnessGenome | None:
        local_ope = OfflineTraceEvaluator.from_payload_bank(
            archive.read_payload_bank(), schema=DEFAULT_COGNITIVE_SCHEMA
        )
        active_ope = local_ope.active_slots()
        tuned_slots = tuple(s for s in slots if s in active_ope)
        if not tuned_slots:
            return None
        local_tuner = ParamsTuner(schema=DEFAULT_COGNITIVE_SCHEMA, seed=1 + generation)
        tuning = local_tuner.tune(
            parent_genome,
            local_ope,
            target_slots=tuned_slots,
            lhs_samples=6,
            cma_generations=2,
            top_k=3,
        )
        for elite in tuning.elites:
            if elite.genome.genome_hash != parent_genome.genome_hash:
                return elite.genome
        return None

    backend = LocalParetoBackend(
        proposer,
        archive=archive,
        schema=DEFAULT_COGNITIVE_SCHEMA,
        params_tuner_fn=_params_tuner_fn,
        seed=1,
    )
    opt_res = backend.optimize(
        GEN0_GENOME,
        lambda g, sc: suite.evaluate_batch(g, sc),
        config=OptimizationConfig(
            generations=1,
            scenarios=tuple(presets),
            target_slots=("leaf_evaluator.py", "frontier_policy.py"),
        ),
    )
    assert len(opt_res.history) == 2

def test_ope_belief_replay_matches_online_tracker_bit_for_bit() -> None:
    """Online HeterogeneousBeliefTracker.observe == OfflineTraceEvaluator belief math.

    Covers sharpness > 1.0 (post-power floor), public_consensus_weight > 0 (L1),
    mixture_decay < 1.0, label_multipliers, 0.0-prior eliminated labels (never
    resurrected), and 1/K multi-class Brier / log-loss.
    """
    mod_code = """
PARAMS = {
    "evidence_sharpness": 1.45,
    "strategic_bias": 1.30,
    "noise_blend": 0.15,
    "mixture_decay": 0.20,
}
PARAM_BOUNDS = {
    "evidence_sharpness": (0.2, 3.0),
    "strategic_bias": (0.25, 3.0),
    "noise_blend": (0.0, 0.8),
    "mixture_decay": (0.0, 0.5),
}
def modulate_observation(payload):
    return {
        "evidence_sharpness": PARAMS["evidence_sharpness"],
        "strategic_bias": PARAMS["strategic_bias"],
        "noise_blend": PARAMS["noise_blend"],
        "mixture_decay": PARAMS["mixture_decay"],
        "label_multipliers": {"spy": 1.25, "servant": 0.85, "eliminated": 3.0},
    }
"""
    genome = GEN0_GENOME.with_slots(
        {"likelihood_modulator.py": mod_code}, genome_id="ope-parity-belief"
    )
    # 3 labels ("spy", "servant", "eliminated") where "eliminated" has exact 0.0 prior.
    public_space = ConstraintSpace(
        entities=("p0", "p1"),
        labels=("spy", "servant", "eliminated"),
        assignments=(
            {"p0": "servant", "p1": "spy"},
            {"p0": "servant", "p1": "servant"},
        ),
        prior_weights=(0.4, 0.6),
    )
    focal_space = ConstraintSpace(
        entities=("p0", "p1"),
        labels=("spy", "servant", "eliminated"),
        assignments=(
            {"p0": "servant", "p1": "spy"},
            {"p0": "servant", "p1": "servant"},
        ),
        prior_weights=(0.3, 0.7),
    )
    runner = SandboxedSlotRunner(
        genome.slots,
        expected_functions={
            s.name: s.entrypoint
            for s in DEFAULT_COGNITIVE_SCHEMA.slots.values()
            if s.entrypoint
        },
    )
    tracker = HeterogeneousBeliefTracker(
        public_space,
        focal_space,
        focal_id="p0",
        slot_runner=runner,
        actor_ids=("p0", "p1"),
    )
    op = ActionLikelihoodOp(
        actor_id="p1",
        action="propose_risky",
        legal_actions=("propose_risky", "pass", "reject"),
        strategic_label_likelihoods={"spy": 0.8, "servant": 0.2, "eliminated": 0.9},
        public_label_likelihoods={"spy": 0.55, "servant": 0.45, "eliminated": 0.5},
        scope="public",
    )
    tracker.apply_op(op, event_scope="public")
    online_post = tracker.posterior("focal")["p1"]
    # Eliminated 0.0-prior label must NEVER be resurrected by tempering or multipliers.
    assert online_post["eliminated"] == 0.0
    assert sum(online_post.values()) == pytest.approx(1.0)

    mod_rec = dict(tracker.modulation_records[-1])
    mod_rec["true_label"] = "spy"
    replay_step = ReplayBeliefStep.model_validate(mod_rec)

    ope = OfflineTraceEvaluator(
        belief_steps=(replay_step,), schema=DEFAULT_COGNITIVE_SCHEMA
    )
    score = ope.evaluate(genome)
    assert score.valid, score.error
    assert score.belief_steps_replayed == 1

    expected_brier, expected_ll, _p_true = multiclass_brier_and_logloss(
        online_post, "spy"
    )
    assert score.brier_score == pytest.approx(expected_brier, abs=1e-12)
    assert score.log_loss == pytest.approx(expected_ll, abs=1e-12)

    # Cross-check direct label_space_tempered_update call.
    prior_arr = np.asarray(
        [replay_step.prior_before[lbl] for lbl in replay_step.labels], dtype=float
    )
    pub_prior_arr = np.asarray(
        [replay_step.public_prior_before[lbl] for lbl in replay_step.labels],
        dtype=float,
    )
    direct_arr, _ = label_space_tempered_update(
        prior_arr,
        replay_step.labels,
        replay_step.label_likelihoods,
        legal_action_count=replay_step.legal_action_count,
        mixture_weights=replay_step.mixture_weights_before,
        prior_weights=replay_step.prior_weights,
        evidence_sharpness=1.45,
        strategic_bias=1.30,
        noise_blend=0.15,
        mixture_decay=0.20,
        label_multipliers={"spy": 1.25, "servant": 0.85, "eliminated": 3.0},
        public_prior=pub_prior_arr,
        public_label_likelihoods=replay_step.public_label_likelihoods,
        likelihood_floor=replay_step.likelihood_floor or 1e-3,
    )
    for idx, lbl in enumerate(replay_step.labels):
        assert float(direct_arr[idx]) == pytest.approx(online_post[lbl], abs=1e-12)

def test_ope_belief_and_shield_fallback_parity_with_multiplicity_and_empty_legal_actions() -> None:
    """4:1 world multiplicity + empty legal_actions L0=0.5 + omitted priority_scores match 1:1."""
    mod_code = """
def modulate_observation(payload):
    return {
        "evidence_sharpness": 1.35,
        "strategic_bias": 1.40,
        "noise_blend": 0.10,
        "mixture_decay": 0.15,
        "label_multipliers": {"Servant": 0.80, "Merlin": 1.90, "Assassin": 3.0},
    }
"""
    frontier_no_scores = """
def appraise_frontier(payload):
    return {
        "credal_conservatism": 0.5,
        "terminal_safety_penalty": 1.2,
        "protect_top_priority": True,
    }
"""
    genome = GEN0_GENOME.with_slots(
        {
            "likelihood_modulator.py": mod_code,
            "frontier_policy.py": frontier_no_scores,
        },
        genome_id="ope-multiplicity-empty-l0",
    )
    # 4 surviving worlds with p1=Servant and 1 surviving world with p1=Merlin (4:1 multiplicity),
    # with non-proportional prior_weights so prior != world-count ratio.
    assignments = (
        {"p0": "Assassin", "p1": "Servant", "p2": "Servant"},
        {"p0": "Assassin", "p1": "Servant", "p2": "Merlin"},
        {"p0": "Assassin", "p1": "Servant", "p2": "Servant"},
        {"p0": "Assassin", "p1": "Servant", "p2": "Merlin"},
        {"p0": "Assassin", "p1": "Merlin", "p2": "Servant"},
    )
    focal_space = ConstraintSpace(
        entities=("p0", "p1", "p2"),
        labels=("Servant", "Merlin", "Assassin"),
        assignments=assignments,
        prior_weights=(0.10, 0.15, 0.10, 0.15, 0.50),
    )
    public_space = ConstraintSpace(
        entities=("p0", "p1", "p2"),
        labels=("Servant", "Merlin", "Assassin"),
        assignments=assignments,
        prior_weights=(0.20, 0.20, 0.20, 0.20, 0.20),
    )
    runner = SandboxedSlotRunner(
        genome.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    tracker = HeterogeneousBeliefTracker(
        public_space,
        focal_space,
        focal_id="p0",
        slot_runner=runner,
        actor_ids=("p0", "p1", "p2"),
    )
    # Empty legal_actions=() exercises L0 = 0.5 online & offline.
    op = ActionLikelihoodOp(
        actor_id="p1",
        action="speech_signal",
        legal_actions=(),
        strategic_label_likelihoods={"Servant": 0.25, "Merlin": 0.75, "Assassin": 0.50},
        scope="public",
    )
    tracker.apply_op(op, event_scope="public")
    online_post = tracker.posterior("focal")["p1"]

    mod_rec = dict(tracker.modulation_records[-1])
    assert mod_rec["legal_action_count"] == 0
    assert mod_rec["label_world_counts"] == {"Servant": 4, "Merlin": 1, "Assassin": 0}
    mod_rec["true_label"] = "Merlin"
    replay_step = ReplayBeliefStep.model_validate(mod_rec)
    assert replay_step.legal_action_count == 0

    ope = OfflineTraceEvaluator(
        belief_steps=(replay_step,), schema=DEFAULT_COGNITIVE_SCHEMA
    )
    score = ope.evaluate(genome)
    assert score.valid, score.error
    expected_brier, expected_ll, _ = multiclass_brier_and_logloss(online_post, "Merlin")
    assert score.brier_score == pytest.approx(expected_brier, abs=1e-12)
    assert score.log_loss == pytest.approx(expected_ll, abs=1e-12)

    # Frontier fallback priority parity when frontier_policy.py omits priority_scores.
    from counterarc.core.epistemic_ir import (
        OutcomeBranchSpec,
        PointLeafSpec,
        SubsetThresholdLeafSpec,
    )

    world = World(":memory:")
    try:
        planner = SpeculativeSignalingPlanner(
            world.timeline("main"), "p0", tracker, runner, voi_weight=0.04
        )
        c_probe = ActionCandidate(
            action_id="probe_risky",
            actor_id="p0",
            domain_features={"signal_value": 0.20},
            outcome_branches=(
                OutcomeBranchSpec(
                    probability=1.0,
                    leaf=SubsetThresholdLeafSpec(
                        entities=("p1",),
                        target_labels=("Merlin",),
                        threshold_count=1,
                        activation_rate=1.0,
                        below_threshold_value=0.60,
                        above_threshold_value=0.20,
                        risk_scale=0.50,
                    ),
                ),
            ),
        )
        c_flat = ActionCandidate(
            action_id="flat_safe",
            actor_id="p0",
            domain_features={"signal_value": 0.20},
            outcome_branches=(
                OutcomeBranchSpec(
                    probability=1.0,
                    leaf=PointLeafSpec(value=0.30, risk=0.0),
                ),
            ),
        )
        plan_res = planner.evaluate(
            (c_probe, c_flat), step=2, actor_id="p0", legal_actions=("probe_risky", "flat_safe")
        )
        focal_ent = float(tracker.entropies()["focal"])
        for plan in plan_res.candidates:
            expected_voi = (
                0.04 * focal_ent * plan.expected_info_gain
                if plan.expected_info_gain > 0.0 and focal_ent > 1e-9
                else 0.0
            )
            assert plan.effective_priority == pytest.approx(
                plan.total_value + expected_voi, abs=1e-12
            )
            sc = ShieldCandidate.from_payload_dict(plan.frontier_candidate())
            shield_single = credal_pareto_shield(
                (sc,),
                raw_policy={"terminal_safety_penalty": 1.2},
                focal_entropy=focal_ent,
                voi_weight=0.04,
            )
            assert shield_single.priority_scores[plan.action_id] == pytest.approx(
                plan.effective_priority, abs=1e-12
            )
    finally:
        world.close()

def test_ope_frontier_replay_matches_online_shield_and_rejects_non_mapping() -> None:
    """Online credal_pareto_shield matches OfflineTraceEvaluator frontier replay 1:1."""
    policy_code = """
PARAMS = {
    "pessimism": 0.25,
    "risk_aversion": 0.30,
    "voi_bonus": 0.40,
    "catastrophic_risk": 0.50,
}
PARAM_BOUNDS = {
    "pessimism": (0.0, 0.5),
    "risk_aversion": (0.0, 1.0),
    "voi_bonus": (0.0, 1.0),
    "catastrophic_risk": (0.2, 0.9),
}
def appraise_frontier(payload):
    return {
        "pessimism": PARAMS["pessimism"],
        "risk_aversion": PARAMS["risk_aversion"],
        "voi_bonus": PARAMS["voi_bonus"],
        "catastrophic_risk": PARAMS["catastrophic_risk"],
        "dominance_eps": 1e-6,
        "protect_top_priority": True,
    }
"""
    genome = GEN0_GENOME.with_slots(
        {"frontier_policy.py": policy_code}, genome_id="ope-parity-frontier"
    )
    class _ActionSpec(TypedDict):
        action_id: str
        unconditional_signal: float
        signal_lower: float
        signal_upper: float
        continuation_value: float
        continuation_lower: float
        continuation_upper: float
        expected_risk: float
        expected_info_gain: float
        terminal_transition: bool
        catastrophic: bool

    actions: list[_ActionSpec] = [
        {
            "action_id": "catastrophic_high_val",
            "unconditional_signal": 0.0,
            "signal_lower": 0.0,
            "signal_upper": 0.0,
            "continuation_value": 0.95,
            "continuation_lower": 0.95,
            "continuation_upper": 0.95,
            "expected_risk": 0.80,
            "expected_info_gain": 0.0,
            "terminal_transition": False,
            "catastrophic": True,  # filtered BEFORE dominance so it cannot dominate safe_voi
        },
        {
            "action_id": "safe_voi",
            "unconditional_signal": 0.0,
            "signal_lower": 0.0,
            "signal_upper": 0.0,
            "continuation_value": 0.55,
            "continuation_lower": 0.50,
            "continuation_upper": 0.60,
            "expected_risk": 0.05,
            "expected_info_gain": 0.50,  # high VoI priority bonus
            "terminal_transition": False,
            "catastrophic": False,
        },
        {
            "action_id": "dominated_low",
            "unconditional_signal": 0.0,
            "signal_lower": 0.0,
            "signal_upper": 0.0,
            "continuation_value": 0.30,
            "continuation_lower": 0.25,
            "continuation_upper": 0.35,
            "expected_risk": 0.15,
            "expected_info_gain": 0.0,
            "terminal_transition": False,
            "catastrophic": False,
        },
    ]

    shield = credal_pareto_shield(
        [
            ShieldCandidate(
                action_id=a["action_id"],
                unconditional_signal=a["unconditional_signal"],
                signal_lower=a["signal_lower"],
                signal_upper=a["signal_upper"],
                continuation_value=a["continuation_value"],
                continuation_lower=a["continuation_lower"],
                continuation_upper=a["continuation_upper"],
                expected_risk=a["expected_risk"],
                expected_info_gain=a["expected_info_gain"],
                catastrophic=a["catastrophic"],
            )
            for a in actions
        ],
        raw_policy={
            "pessimism": 0.25,
            "risk_aversion": 0.30,
            "voi_bonus": 0.40,
            "dominance_eps": 1e-6,
            "protect_top_priority": True,
        },
        focal_entropy=0.5,
        voi_weight=0.04,
        frontier_handles_voi=True,
    )
    assert shield.surviving_ids == ("safe_voi",)
    assert set(shield.pruned_ids) == {"catastrophic_high_val", "dominated_low"}

    # Verify SpeculativeSignalingPlanner._apply_shield agrees identically.
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        space = ConstraintSpace(
            entities=("p0", "p1"),
            labels=("spy", "servant"),
            assignments=(
                {"p0": "servant", "p1": "spy"},
                {"p0": "servant", "p1": "servant"},
            ),
        )
        runner = SandboxedSlotRunner(
            genome.slots,
            expected_functions={
                s.name: s.entrypoint
                for s in DEFAULT_COGNITIVE_SCHEMA.slots.values()
                if s.entrypoint
            },
        )
        tracker = HeterogeneousBeliefTracker(
            space, focal_id="p0", slot_runner=runner, actor_ids=("p0", "p1")
        )
        planner = SpeculativeSignalingPlanner(
            timeline, "p0", tracker, runner
        )
        planned = [
            PlannedAction(
                action_id=a["action_id"],
                actor_id="p0",
                label=a["action_id"],
                unconditional_signal=a["unconditional_signal"],
                public_exposure=0.0,
                continuation_value=a["continuation_value"],
                total_value=a["continuation_value"],
                terminal_transition=a["terminal_transition"],
                catastrophic=a["catastrophic"],
                continuation_lower=a["continuation_lower"],
                continuation_upper=a["continuation_upper"],
                unconditional_signal_lower=a["signal_lower"],
                unconditional_signal_upper=a["signal_upper"],
                expected_risk=a["expected_risk"],
                expected_info_gain=a["expected_info_gain"],
            )
            for a in actions
        ]
        surviving, pruned = planner._apply_shield(planned)
        assert tuple(p.action_id for p in surviving) == shield.surviving_ids
        assert set(pruned) == set(shield.pruned_ids)
    finally:
        world.close()

    # Verify OfflineTraceEvaluator agrees identically.
    rec = ReplayFrontierRecord(
        payload={"actions": actions, "focal_entropy": 0.5, "public_entropy": 0.5},
        chosen_action_id="safe_voi",
        best_action_id="safe_voi",
        realized_utility=1.0,
    )
    ope = OfflineTraceEvaluator(
        frontier_records=(rec,), schema=DEFAULT_COGNITIVE_SCHEMA
    )
    score = ope.evaluate(genome)
    assert score.valid, score.error
    assert score.frontier_records_replayed == 1
    assert score.catastrophic_prune_penalty == pytest.approx(0.0)

    # Non-Mapping policy return must be rejected as invalid.
    bad_genome = GEN0_GENOME.with_slots(
        {"frontier_policy.py": "def appraise_frontier(payload):\n    return 123\n"},
        genome_id="bad-frontier",
    )
    bad_score = ope.evaluate(bad_genome)
    assert bad_score.valid is False


def test_offline_ope_and_harvester_strip_catastrophic_before_appraise_frontier() -> None:
    from counterarc.core.trace import EpisodeCognitiveTrace, PlannerTurnTrace
    from counterarc.suite.harvester import PayloadHarvester

    # Frontier policy asserts it NEVER receives catastrophic actions when non-catastrophic exist.
    strict_frontier_code = """
def appraise_frontier(payload):
    actions = payload.get("actions", ())
    for act in actions:
        if act.get("catastrophic", False):
            raise ValueError("catastrophic action leaked into appraise_frontier payload")
    return {
        "credal_conservatism": 0.5,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": 1.0,
        "protect_top_priority": True,
        "priority_scores": {a["action_id"]: float(a.get("continuation_value", 0.0)) for a in actions},
        "soft_veto_ids": [],
    }
"""
    genome = GEN0_GENOME.with_slots(
        {"frontier_policy.py": strict_frontier_code}, genome_id="strict-cat-filter"
    )

    actions = [
        {
            "action_id": "cat_bad",
            "unconditional_signal": 0.0,
            "continuation_value": 1.0,
            "expected_risk": 0.9,
            "catastrophic": True,
        },
        {
            "action_id": "safe_good",
            "unconditional_signal": 0.0,
            "continuation_value": 0.6,
            "expected_risk": 0.05,
            "catastrophic": False,
        },
        {
            "action_id": "safe_worse",
            "unconditional_signal": 0.0,
            "continuation_value": 0.2,
            "expected_risk": 0.1,
            "catastrophic": False,
        },
    ]
    rec = ReplayFrontierRecord(
        payload={"actions": actions, "focal_entropy": 0.5, "public_entropy": 0.5},
        chosen_action_id="safe_good",
        best_action_id="safe_good",
        realized_utility=1.0,
    )
    ope = OfflineTraceEvaluator(
        frontier_records=(rec,), schema=DEFAULT_COGNITIVE_SCHEMA
    )
    score = ope.evaluate(genome)
    assert score.valid, score.error
    assert score.frontier_records_replayed == 1

    # Also verify PayloadHarvester strips catastrophic actions from harvested payload["actions"].
    from counterarc.core.channels import SeatOutcome
    from counterarc.core.match import MatchRecord
    from counterarc.core.topology import GameTopology
    from counterarc.league.anti_cipher import AntiCipherReport
    from counterarc.league.rotation import SeatRoleAssignment
    from counterarc.league.runner import (
        DealEvaluationResult,
        PopulationAggregate,
        RotationGameRecord,
    )

    trace = EpisodeCognitiveTrace(
        seat_id="p0",
        planner_turns=(
            PlannerTurnTrace(
                step=1,
                stage_id="act",
                surviving_ids=("safe_good",),
                catastrophic_ids=("cat_bad",),
                selected_action_id="safe_good",
                candidate_summaries=tuple(actions),
            ),
        ),
    )
    match_rec = MatchRecord(
        seat_outcomes={
            "p0": SeatOutcome(
                seat_id="p0", faction_id="f0", raw_utility=1.0, normalized_utility=1.0, wins=1
            )
        },
        cognitive_traces={"p0": trace},
    )
    topo = GameTopology(
        payoff_kind="cooperative",
        factions=("f0",),
        seat_factions={"p0": "f0"},
    )
    rot = RotationGameRecord(
        rotation_index=0,
        assignments=(
            SeatRoleAssignment(
                seat_id="p0", faction_id="f0", owner="candidate", policy_id="cand"
            ),
        ),
        record=match_rec,
        candidate_seats=("p0",),
        opponent_seats=(),
        candidate_faction="f0",
        candidate_win=True,
        opponent_win=False,
        anti_cipher=AntiCipherReport(passed=True, score=1.0),
        seed=0,
    )
    deal = DealEvaluationResult(
        deal_id="d0",
        preset={},
        topology=topo,
        rotations=(rot,),
        candidate=PopulationAggregate(games=1, wins=1, normalized_utility_sum=1.0),
        opponent=PopulationAggregate(),
        candidate_by_faction={"f0": PopulationAggregate(games=1, wins=1, normalized_utility_sum=1.0)},
        utility_delta=1.0,
        anti_cipher=AntiCipherReport(passed=True, score=1.0),
    )
    harvested = PayloadHarvester(DEFAULT_COGNITIVE_SCHEMA).harvest_deal(deal)
    assert len(harvested.frontiers) == 1
    harvested_ids = [a["action_id"] for a in harvested.frontiers[0]["payload"]["actions"]]
    assert "cat_bad" not in harvested_ids
    assert harvested_ids == ["safe_good", "safe_worse"]


def test_ope_frontier_ast_voi_detection_and_handles_voi_override() -> None:
    """Offline OPE matches online AST VoI detection and explicit handles_voi overrides."""
    # Two actions tied on total_value (0.50); only "probe" has positive expected_info_gain.
    rec = ReplayFrontierRecord(
        payload={
            "actions": [
                {
                    "action_id": "probe",
                    "unconditional_signal": 0.0,
                    "signal_lower": 0.0,
                    "signal_upper": 0.0,
                    "continuation_value": 0.50,
                    "continuation_lower": 0.50,
                    "continuation_upper": 0.50,
                    "expected_risk": 0.0,
                    "expected_info_gain": 0.60,
                    "total_value": 0.50,
                    "terminal_transition": False,
                },
                {
                    "action_id": "flat",
                    "unconditional_signal": 0.0,
                    "signal_lower": 0.0,
                    "signal_upper": 0.0,
                    "continuation_value": 0.50,
                    "continuation_lower": 0.50,
                    "continuation_upper": 0.50,
                    "expected_risk": 0.0,
                    "expected_info_gain": 0.0,
                    "total_value": 0.50,
                    "terminal_transition": False,
                },
            ],
            "focal_entropy": 1.0,
            "public_entropy": 1.0,
        },
        chosen_action_id="probe",
        best_action_id="probe",
        realized_utility=1.0,
    )
    ope = OfflineTraceEvaluator(
        frontier_records=(rec,),
        schema=DEFAULT_COGNITIVE_SCHEMA,
        voi_weight=0.04,
    )

    # Comment/docstring mentioning expected_info_gain still gets Core's VoI tie-breaker -> ranking 1.0.
    comment_genome = GEN0_GENOME.with_slots(
        {
            "frontier_policy.py": (
                '"""Docstring mentioning expected_info_gain."""\n'
                "def appraise_frontier(payload):\n"
                "    # expected_info_gain comment\n"
                "    return {\n"
                "        'credal_conservatism': 0.5,\n"
                "        'priority_scores': {a['action_id']: a['total_value'] for a in payload['actions']},\n"
                "    }\n"
            )
        },
        genome_id="ope-comment-voi",
    )
    # Explicit handles_voi=True suppresses Core's VoI tie-breaker -> exact tie -> ranking 0.5.
    explicit_true_genome = GEN0_GENOME.with_slots(
        {
            "frontier_policy.py": (
                "def appraise_frontier(payload):\n"
                "    return {\n"
                "        'credal_conservatism': 0.5,\n"
                "        'handles_voi': True,\n"
                "        'priority_scores': {a['action_id']: a['total_value'] for a in payload['actions']},\n"
                "    }\n"
            )
        },
        genome_id="ope-handles-voi-true",
    )
    # Explicit handles_voi=False keeps Core's VoI tie-breaker even though code reads expected_info_gain -> 1.0.
    explicit_false_genome = GEN0_GENOME.with_slots(
        {
            "frontier_policy.py": (
                "def appraise_frontier(payload):\n"
                "    return {\n"
                "        'credal_conservatism': 0.5,\n"
                "        'handles_voi': False,\n"
                "        'priority_scores': {\n"
                "            a['action_id']: a['total_value'] + 0.0 * a['expected_info_gain']\n"
                "            for a in payload['actions']\n"
                "        },\n"
                "    }\n"
            )
        },
        genome_id="ope-handles-voi-false",
    )

    s_comment = ope.evaluate(comment_genome)
    s_true = ope.evaluate(explicit_true_genome)
    s_false = ope.evaluate(explicit_false_genome)
    assert s_comment.valid and s_comment.q_ranking_score == pytest.approx(1.0)
    assert s_true.valid and s_true.q_ranking_score == pytest.approx(0.5)
    assert s_false.valid and s_false.q_ranking_score == pytest.approx(1.0)


def test_ope_backfills_legacy_partial_bank_and_direct_records() -> None:
    """OfflineTraceEvaluator backfills missing guaranteed keys in bank & direct records."""
    from counterarc.optimizers.offline_ope import ReplayLeafRecord

    strict_genome = GEN0_GENOME.with_slots(
        {
            "likelihood_modulator.py": (
                "def modulate_observation(payload):\n"
                "    s = clamp(\n"
                "        1.0 + payload['prior_surprise'] + 0.1 * payload['actor_frequency_excess']\n"
                "        + 0.05 * payload['expected_action_likelihood'] + 0.05 * payload['prior_plausibility'],\n"
                "        0.25, 4.0,\n"
                "    )\n"
                "    return {'evidence_sharpness': s, 'strategic_bias': 1.0, 'noise_blend': 0.0}\n"
            ),
            "leaf_evaluator.py": (
                "def score_nonterminal_leaf(payload):\n"
                "    _ = (payload['outcome'], payload['action_id'], payload['focal_id'], payload['branch_probability'])\n"
                "    return payload['value'] + 0.5 * payload['expected_info_gain'] - payload['risk']\n"
            ),
            "frontier_policy.py": (
                "def appraise_frontier(payload):\n"
                "    _ = payload['focal_id']\n"
                "    scores = {}\n"
                "    for a in payload['actions']:\n"
                "        assert a['signal_lower'] <= a['unconditional_signal'] + 1e-12\n"
                "        scores[a['action_id']] = (\n"
                "            a['total_value'] + 0.1 * a['safety_value']\n"
                "            - 0.1 * a['credal_width'] + 0.2 * a['expected_info_gain']\n"
                "        )\n"
                "    return {\n"
                "        'credal_conservatism': 0.5,\n"
                "        'priority_scores': scores,\n"
                "        'soft_veto_ids': [],\n"
                "    }\n"
            ),
        },
        genome_id="strict-ope-backfill",
    )

    partial_bank = {
        "likelihood_modulator.py": [
            {
                "actor_id": "p1",
                "payload": {
                    "labels": ["a", "b"],
                    "actor_prior": {"a": 0.5, "b": 0.5},
                    "label_likelihoods": {"a": 0.8, "b": 0.2},
                    "is_actor_pinned": False,
                },
                "labels": ["a", "b"],
                "label_likelihoods": {"a": 0.8, "b": 0.2},
                "true_label": "a",
                "prior_before": {"a": 0.5, "b": 0.5},
            }
        ],
        "leaf_evaluator.py": [
            {"payload": {"value": 0.9, "risk": 0.1}, "realized_utility": 1.0},
            {"payload": {"value": 0.1, "risk": 0.8}, "realized_utility": 0.0},
        ],
        "frontier_policy.py": [
            {
                "payload": {
                    "actions": [
                        {
                            "action_id": "neg_sig_better",
                            "unconditional_signal": -0.2,
                            "continuation_value": 0.9,
                            "expected_risk": 0.05,
                        },
                        {
                            "action_id": "neg_sig_worse",
                            "unconditional_signal": -0.5,
                            "continuation_value": 0.2,
                            "expected_risk": 0.30,
                        },
                    ],
                    "focal_entropy": 0.6,
                    "public_entropy": 0.6,
                },
                "chosen_action_id": "neg_sig_better",
                "best_action_id": "neg_sig_better",
                "realized_utility": 1.0,
            }
        ],
    }

    # 1. Via from_payload_bank (also verifies signal_lower == -0.2, not 0.0).
    ope_bank = OfflineTraceEvaluator.from_payload_bank(
        partial_bank, schema=DEFAULT_COGNITIVE_SCHEMA
    )
    assert ope_bank.frontier_records[0].payload["actions"][0]["signal_lower"] == pytest.approx(-0.2)
    score_bank = ope_bank.evaluate(strict_genome)
    assert score_bank.valid, score_bank.error
    assert score_bank.belief_steps_replayed == 1
    assert score_bank.leaf_records_replayed == 2
    assert score_bank.frontier_records_replayed == 1

    # 2. Via direct constructor with raw partial Replay* records.
    ope_direct = OfflineTraceEvaluator(
        schema=DEFAULT_COGNITIVE_SCHEMA,
        belief_steps=(ReplayBeliefStep.model_validate(partial_bank["likelihood_modulator.py"][0]),),
        leaf_records=(
            ReplayLeafRecord(payload={"value": 0.9, "risk": 0.1}, realized_utility=1.0),
            ReplayLeafRecord(payload={"value": 0.1, "risk": 0.8}, realized_utility=0.0),
        ),
        frontier_records=(
            ReplayFrontierRecord.model_validate(partial_bank["frontier_policy.py"][0]),
        ),
    )
    score_direct = ope_direct.evaluate(strict_genome)
    assert score_direct.valid, score_direct.error
    assert score_direct.combined_score == pytest.approx(score_bank.combined_score, abs=1e-12)
