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
