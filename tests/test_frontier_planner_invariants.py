"""Tests for Core credal-frontier planner invariants.

Verifies terminal-leaf short-circuiting, non-terminal score clamping,
catastrophic filtering, non-empty frontiers, and credal conservatism.
"""

from __future__ import annotations

import pytest
from canonarc import World
from canonarc.tom import ConstraintSpace

from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.core.types import ActionCandidate
from counterarc.runtime.belief_tracker import HeterogeneousBeliefTracker
from counterarc.runtime.genome import GEN0_GENOME
from counterarc.runtime.speculative_planner import SpeculativeSignalingPlanner


def _simple_tracker(genome=GEN0_GENOME) -> HeterogeneousBeliefTracker:
    entities = ("seat_0", "seat_1", "seat_2")
    counts = {"good": 2, "evil": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    focal = ConstraintSpace.from_label_counts(
        entities, counts, pinned_labels={"seat_0": ["good"]}
    )
    return HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="seat_0",
        slot_runner=SandboxedSlotRunner(genome.slots),
    )


def test_core_short_circuits_terminal_leaves_and_clamps_nonterminal_scores() -> None:
    exploding_leaf_genome = GEN0_GENOME.with_slot(
        "leaf_evaluator.py",
        "def score_nonterminal_leaf(payload):\n"
        "    leaf = payload.get('leaf') or {}\n"
        "    if leaf.get('terminal'):\n"
        "        raise RuntimeError('Core must never call leaf_evaluator on terminal leaves!')\n"
        "    return 500.0\n",
    )
    world = World(":memory:")
    try:
        planner = SpeculativeSignalingPlanner(
            world.timeline("main"),
            "seat_0",
            _simple_tracker(exploding_leaf_genome),
            SandboxedSlotRunner(exploding_leaf_genome.slots),
            simulate_timeline=False,
        )
        terminal_cand = ActionCandidate(
            action_id="end_now",
            actor_id="seat_0",
            terminal=True,
            outcome_branches=(
                {"probability": 1.0, "terminal": True, "leaf": {"value": 999.0, "terminal": True}},
            ),
        )
        mixed_cand = ActionCandidate(
            action_id="continue",
            actor_id="seat_0",
            outcome_branches=(
                {"probability": 0.5, "terminal": True, "leaf": {"value": 999.0, "terminal": True}},
                {"probability": 0.5, "terminal": False, "leaf": {"value": 1.0}},
            ),
        )
        result = planner.evaluate(
            [terminal_cand, mixed_cand],
            step=1,
            actor_id="seat_0",
            legal_actions=("end_now", "continue"),
        )
        # Terminal branch short-circuits to 0.0 without hitting RuntimeError, and non-terminal 500.0 clamps to 10.0.
        assert result.by_id("continue").continuation_value == pytest.approx(0.5 * 10.0)
        assert "end_now" in result.pruned_action_ids
    finally:
        world.close()


def test_core_enforces_catastrophic_filter_nonempty_frontier_and_credal_conservatism() -> None:
    # Adversarial frontier_policy tries to boost a catastrophic action and veto everything.
    adversarial_frontier = """def appraise_frontier(payload):
    cands = list(payload.get("actions") or [])
    return {
        "credal_conservatism": 1.0,
        "priority_scores": {"doom": 999.0, "safe": 2.0, "risky": 1.0},
        "soft_veto_ids": [c.get("action_id") for c in cands],
    }
"""
    strict_point_frontier = """def appraise_frontier(payload):
    return {
        "credal_conservatism": 0.0,
        "priority_scores": {"safe": 1.0, "risky": 0.5},
        "soft_veto_ids": [],
    }
"""
    world = World(":memory:")
    try:
        identical_public = {"public_label_likelihoods": {"evil": 0.5, "good": 0.5}}
        doom = ActionCandidate(
            action_id="doom",
            actor_id="seat_0",
            catastrophic=True,
            public_observation=identical_public,
            outcome_branches=({"probability": 1.0, "leaf": {"value": 9.0, "risk": 0.0}},),
        )
        # Under _simple_tracker, seat_1 has P(evil) = 0.5 and P(good) = 0.5 -> genuine credal interval!
        # "safe" has slightly higher point continuation (0.5 vs 0.45) and lower risk (0.0 vs 0.0),
        # while both have overlapping credal intervals over focal worlds (seat_1 evil vs good).
        safe = ActionCandidate(
            action_id="safe",
            actor_id="seat_0",
            public_observation=identical_public,
            outcome_branches=(
                {
                    "probability": 1.0,
                    "belief_eval": {
                        "entities": ["seat_1"],
                        "target_labels": ["evil"],
                        "clean_value": 1.0,
                        "tainted_value": 0.0,
                        "risk_scale": 0.0,
                    },
                },
            ),
        )
        risky = ActionCandidate(
            action_id="risky",
            actor_id="seat_0",
            public_observation=identical_public,
            outcome_branches=(
                {
                    "probability": 1.0,
                    "belief_eval": {
                        "entities": ["seat_1"],
                        "target_labels": ["evil"],
                        "clean_value": 0.9,
                        "tainted_value": 0.0,
                        "risk_scale": 0.0,
                    },
                },
            ),
        )

        # 1. With adversarial frontier_policy (gamma=1.0 + veto all):
        #    - "doom" is unconditionally removed by Core.
        #    - soft_veto_ids cannot empty the frontier.
        #    - overlapping credal intervals keep both "safe" and "risky".
        g_adv = GEN0_GENOME.with_slot("frontier_policy.py", adversarial_frontier)
        p_adv = SpeculativeSignalingPlanner(
            world.timeline("main"),
            "seat_0",
            _simple_tracker(g_adv),
            SandboxedSlotRunner(g_adv.slots),
            simulate_timeline=False,
        )
        res_adv = p_adv.evaluate(
            [doom, safe, risky],
            step=1,
            actor_id="seat_0",
            legal_actions=("doom", "safe", "risky"),
        )
        kept_adv = {p.action_id for p in res_adv.candidates}
        assert "doom" not in kept_adv
        assert "doom" in res_adv.pruned_action_ids
        assert kept_adv == {"safe", "risky"}
        assert res_adv.by_id("safe").effective_priority > res_adv.by_id("risky").effective_priority

        # 2. With credal_conservatism=0.0 (point dominance):
        #    "safe" dominates "risky" on (signal=0>=0, cont=0.5>0.45, safety=0>=0) -> "risky" pruned!
        g_pt = GEN0_GENOME.with_slot("frontier_policy.py", strict_point_frontier)
        p_pt = SpeculativeSignalingPlanner(
            world.timeline("main"),
            "seat_0",
            _simple_tracker(g_pt),
            SandboxedSlotRunner(g_pt.slots),
            simulate_timeline=False,
        )
        res_pt = p_pt.evaluate(
            [doom, safe, risky],
            step=1,
            actor_id="seat_0",
            legal_actions=("doom", "safe", "risky"),
        )
        assert {p.action_id for p in res_pt.candidates} == {"safe"}
        assert "risky" in res_pt.pruned_action_ids
    finally:
        world.close()


def _leaf_branch(value: float, probability: float = 1.0) -> tuple[dict[str, object], ...]:
    return (
        {
            "probability": probability,
            "leaf": {
                "value": value,
                "confidence": 1.0,
                "support": 1.0,
                "risk": 0.0,
            },
        },
    )


def _planner(genome=GEN0_GENOME) -> tuple[World, SpeculativeSignalingPlanner]:
    world = World(":memory:")
    planner = SpeculativeSignalingPlanner(
        world.timeline("main"),
        "seat_0",
        _simple_tracker(genome),
        SandboxedSlotRunner(genome.slots),
        simulate_timeline=False,
    )
    return world, planner


def test_planned_action_credal_bounds_and_frontier_payload_fields() -> None:
    world, planner = _planner()
    try:
        candidate = ActionCandidate(
            action_id="act",
            actor_id="seat_0",
            outcome_branches=(
                {
                    "probability": 0.5,
                    "leaf": {
                        "value": 1.0,
                        "confidence": 1.0,
                        "support": 1.0,
                        "risk": 0.0,
                    },
                    "leaf_lower": {
                        "value": 0.5,
                        "confidence": 1.0,
                        "support": 1.0,
                        "risk": 0.0,
                    },
                    "leaf_upper": {
                        "value": 1.5,
                        "confidence": 1.0,
                        "support": 1.0,
                        "risk": 0.0,
                    },
                },
                {"probability": 0.5, "terminal": True, "leaf": {"value": 99.0}},
            ),
        )
        result = planner.evaluate(
            [candidate],
            step=1,
            actor_id="seat_0",
            legal_actions=("act",),
        )
        plan = result.by_id("act")
        assert plan.continuation_lower < plan.continuation_value < plan.continuation_upper
        assert plan.unconditional_signal_lower == pytest.approx(
            plan.unconditional_signal
        )
        assert plan.unconditional_signal_upper == pytest.approx(
            plan.unconditional_signal
        )
        candidate_payload = plan.frontier_candidate()
        for key in (
            "signal_lower",
            "signal_upper",
            "signal_width",
            "continuation_lower",
            "continuation_upper",
            "continuation_width",
            "credal_width",
            "safety_value",
            "total_value",
        ):
            assert key in candidate_payload
        assert candidate_payload["signal_width"] == pytest.approx(
            plan.unconditional_signal_upper - plan.unconditional_signal_lower
        )
        assert candidate_payload["continuation_width"] == pytest.approx(
            plan.continuation_upper - plan.continuation_lower
        )
        assert candidate_payload["credal_width"] == pytest.approx(
            candidate_payload["signal_width"] + candidate_payload["continuation_width"]
        )
        assert candidate_payload["safety_value"] == pytest.approx(plan.safety_value)
        assert candidate_payload["total_value"] == pytest.approx(plan.total_value)
    finally:
        world.close()


def test_conditional_branch_features_propagate_with_ballot_approve() -> None:
    world, planner = _planner()
    try:
        candidate = ActionCandidate(
            action_id="approve",
            actor_id="seat_0",
            metadata={"domain_features": {"ballot_approve": True, "custom": 7.0}},
            outcome_branches=(
                {
                    "probability": 0.6,
                    "leaf": {
                        "value": 1.0,
                        "confidence": 1.0,
                        "support": 1.0,
                        "risk": 0.0,
                        "fail_probability": 0.2,
                    },
                },
                {
                    "probability": 0.4,
                    "leaf": {
                        "value": 0.5,
                        "confidence": 1.0,
                        "support": 1.0,
                        "risk": 0.0,
                        "fail_probability": 0.8,
                    },
                },
            ),
        )
        result = planner.evaluate(
            [candidate],
            step=1,
            actor_id="seat_0",
            legal_actions=("approve",),
        )
        features = result.by_id("approve").metadata["domain_features"]
        assert features["ballot_approve"] is True
        assert features["custom"] == pytest.approx(7.0)
        assert features["fail_probability"] == pytest.approx(0.44)

        partial = ActionCandidate(
            action_id="partial",
            actor_id="seat_0",
            metadata={"domain_features": {"ballot_approve": False}},
            outcome_branches=(
                {
                    "probability": 0.6,
                    "leaf": {
                        "value": 1.0,
                        "confidence": 1.0,
                        "support": 1.0,
                        "risk": 0.0,
                        "fail_probability": 0.2,
                    },
                },
                {
                    "probability": 0.4,
                    "leaf": {
                        "value": 0.5,
                        "confidence": 1.0,
                        "support": 1.0,
                        "risk": 0.0,
                    },
                },
            ),
        )
        partial_result = planner.evaluate(
            [partial],
            step=1,
            actor_id="seat_0",
            legal_actions=("partial",),
        )
        partial_features = partial_result.by_id("partial").metadata["domain_features"]
        assert partial_features["ballot_approve"] is False
        # Normalized by the total branch weight that defines the key (0.6).
        assert partial_features["fail_probability"] == pytest.approx(0.2)
    finally:
        world.close()


def test_pareto_axes_always_include_continuation() -> None:
    signal_only_policy = """def appraise_frontier(payload):
    return {"credal_conservatism": 0.0, "dominance_epsilon": 0.0, "pareto_axes": ["signal"]}
"""
    genome = GEN0_GENOME.with_slot("frontier_policy.py", signal_only_policy)
    world, planner = _planner(genome)
    try:
        signal_better = ActionCandidate(
            action_id="signal_only",
            actor_id="seat_0",
            metadata={"signal_value": 1.0},
            outcome_branches=_leaf_branch(0.0),
        )
        continuation_better = ActionCandidate(
            action_id="continuation_only",
            actor_id="seat_0",
            metadata={"signal_value": 0.0},
            outcome_branches=_leaf_branch(2.0),
        )
        result = planner.evaluate(
            [signal_better, continuation_better],
            step=1,
            actor_id="seat_0",
            legal_actions=("signal_only", "continuation_only"),
        )
        # Without the mandatory continuation axis, signal_only would dominate.
        assert {plan.action_id for plan in result.candidates} == {
            "signal_only",
            "continuation_only",
        }
    finally:
        world.close()


def test_terminal_safety_penalty_is_stored_on_planned_action() -> None:
    policy = """def appraise_frontier(payload):
    return {
        "credal_conservatism": 0.0,
        "dominance_epsilon": 0.0,
        "terminal_safety_penalty": 0.5,
        "priority_scores": {"end": 1.0, "go": 1.0},
        "soft_veto_ids": [],
    }
"""
    genome = GEN0_GENOME.with_slot("frontier_policy.py", policy)
    world, planner = _planner(genome)
    try:
        terminal = ActionCandidate(
            action_id="end",
            actor_id="seat_0",
            terminal=True,
            metadata={"signal_value": 1.0},
        )
        continuing = ActionCandidate(
            action_id="go",
            actor_id="seat_0",
            metadata={"signal_value": 0.0},
            outcome_branches=_leaf_branch(2.0),
        )
        result = planner.evaluate(
            [terminal, continuing],
            step=1,
            actor_id="seat_0",
            legal_actions=("end", "go"),
        )
        end_plan = result.by_id("end")
        assert end_plan.terminal_transition is True
        assert end_plan.terminal_safety_penalty == pytest.approx(0.5)
        assert end_plan.safety_value == pytest.approx(
            -end_plan.expected_risk - 0.5
        )
        assert end_plan.frontier_candidate()["safety_value"] == pytest.approx(
            end_plan.safety_value
        )
        go_plan = result.by_id("go")
        assert go_plan.terminal_safety_penalty == pytest.approx(0.5)
        assert go_plan.safety_value == pytest.approx(-go_plan.expected_risk)
    finally:
        world.close()


def test_protect_top_priority_is_scoped_to_undominated_candidates() -> None:
    policy = """def appraise_frontier(payload):
    return {
        "credal_conservatism": 0.0,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation", "safety"],
        "protect_top_priority": True,
        "priority_scores": {"dominated": 100.0, "top": 5.0, "second": 3.0},
        "soft_veto_ids": ["top", "second"],
    }
"""
    genome = GEN0_GENOME.with_slot("frontier_policy.py", policy)
    world, planner = _planner(genome)
    try:
        dominated = ActionCandidate(
            action_id="dominated",
            actor_id="seat_0",
            metadata={"signal_value": 0.0},
            outcome_branches=_leaf_branch(0.0),
        )
        top = ActionCandidate(
            action_id="top",
            actor_id="seat_0",
            metadata={"signal_value": 2.0},
            outcome_branches=_leaf_branch(0.5),
        )
        second = ActionCandidate(
            action_id="second",
            actor_id="seat_0",
            metadata={"signal_value": 0.0},
            outcome_branches=_leaf_branch(2.0),
        )
        result = planner.evaluate(
            [dominated, top, second],
            step=1,
            actor_id="seat_0",
            legal_actions=("dominated", "top", "second"),
        )
        assert {plan.action_id for plan in result.candidates} == {"top"}
        assert "second" in result.pruned_action_ids
        assert "dominated" in result.pruned_action_ids
    finally:
        world.close()


def test_soft_veto_ids_accepts_set_and_frozenset_collections() -> None:
    for literal in ('{"veto_me"}', 'frozenset({"veto_me"})'):
        policy = f"""def appraise_frontier(payload):
    return {{
        "credal_conservatism": 0.0,
        "dominance_epsilon": 0.0,
        "soft_veto_ids": {literal},
    }}
"""
        genome = GEN0_GENOME.with_slot("frontier_policy.py", policy)
        world, planner = _planner(genome)
        try:
            veto_me = ActionCandidate(
                action_id="veto_me",
                actor_id="seat_0",
                metadata={"signal_value": 1.0},
                outcome_branches=_leaf_branch(0.5),
            )
            keep_me = ActionCandidate(
                action_id="keep_me",
                actor_id="seat_0",
                metadata={"signal_value": 0.0},
                outcome_branches=_leaf_branch(2.0),
            )
            result = planner.evaluate(
                [veto_me, keep_me],
                step=1,
                actor_id="seat_0",
                legal_actions=("veto_me", "keep_me"),
            )
            assert {plan.action_id for plan in result.candidates} == {"keep_me"}
            assert "veto_me" in result.pruned_action_ids
        finally:
            world.close()
