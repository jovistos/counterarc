"""Tests for Core credal-frontier planner invariants on the v2 typed lookahead IR.

Verifies terminal short-circuiting, catastrophic filtering, the credal-interval
Pareto shield, the mandatory continuation axis, soft-veto semantics, priority
ranking, and all typed ``ActionCandidate`` lookahead specs.
"""

from __future__ import annotations

import pytest
from canonarc import World
from canonarc.tom import ConstraintSpace

from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    CommitmentEffectSpec,
    CredalLeafSpec,
    ObservationEvent,
    OutcomeBranchSpec,
    PointLeafSpec,
    SubsetProbabilityTarget,
    SubsetThresholdLeafSpec,
    SubsetZeroGuard,
)
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.runtime.belief_tracker import HeterogeneousBeliefTracker
from counterarc.runtime.genome import GEN0_GENOME
from counterarc.runtime.memory import WorldMemoryAdapter
from counterarc.runtime.planner import SpeculativeSignalingPlanner


def _tracker(
    genome=GEN0_GENOME,
    *,
    focal_pins: tuple[str, ...] = ("seat_0",),
) -> HeterogeneousBeliefTracker:
    entities = ("seat_0", "seat_1", "seat_2")
    counts = {"good": 2, "evil": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    focal = ConstraintSpace.from_label_counts(
        entities,
        counts,
        pinned_labels={seat: ["good"] for seat in focal_pins},
    )
    return HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="seat_0",
        slot_runner=SandboxedSlotRunner(genome.slots),
    )


def _planner(
    genome=GEN0_GENOME,
    *,
    tracker: HeterogeneousBeliefTracker | None = None,
) -> tuple[World, SpeculativeSignalingPlanner]:
    world = World(":memory:")
    planner = SpeculativeSignalingPlanner(
        world.timeline("main"),
        "seat_0",
        tracker or _tracker(genome),
        SandboxedSlotRunner(genome.slots),
        simulate_timeline=False,
    )
    return world, planner


def _point_branch(value: float, probability: float = 1.0) -> OutcomeBranchSpec:
    return OutcomeBranchSpec(
        probability=probability,
        leaf=PointLeafSpec(value=value, confidence=1.0, support=1.0, risk=0.0),
    )


def _credal_candidate(
    action_id: str,
    *,
    expected: float,
    lower: float,
    upper: float,
) -> ActionCandidate:
    return ActionCandidate(
        action_id=action_id,
        actor_id="seat_0",
        outcome_branches=(
            OutcomeBranchSpec(
                probability=1.0,
                leaf=CredalLeafSpec(
                    expected=PointLeafSpec(value=expected),
                    lower=PointLeafSpec(value=lower),
                    upper=PointLeafSpec(value=upper),
                ),
            ),
        ),
    )


def test_terminal_leaves_score_zero_and_catastrophic_actions_are_stripped() -> None:
    exploding_leaf_genome = GEN0_GENOME.with_slot(
        "leaf_evaluator.py",
        "def score_nonterminal_leaf(payload):\n"
        "    if payload.get('value', 0.0) >= 999.0:\n"
        "        raise RuntimeError('Core must never score a terminal leaf!')\n"
        "    return 500.0\n",
    )
    world, planner = _planner(exploding_leaf_genome)
    try:
        terminal = ActionCandidate(
            action_id="end_now",
            actor_id="seat_0",
            terminal=True,
            outcome_branches=(
                OutcomeBranchSpec(
                    probability=1.0,
                    terminal=True,
                    leaf=PointLeafSpec(value=999.0, terminal=True),
                ),
            ),
        )
        mixed = ActionCandidate(
            action_id="continue",
            actor_id="seat_0",
            outcome_branches=(
                OutcomeBranchSpec(
                    probability=0.5,
                    terminal=True,
                    leaf=PointLeafSpec(value=999.0, terminal=True),
                ),
                OutcomeBranchSpec(
                    probability=0.5,
                    terminal=False,
                    leaf=PointLeafSpec(value=1.0),
                ),
            ),
        )
        result = planner.evaluate(
            [terminal, mixed],
            step=1,
            actor_id="seat_0",
            legal_actions=("end_now", "continue"),
        )
        # Terminal branches never reach the leaf evaluator; the non-terminal
        # 500.0 score clamps to 10.0 and is weighted by the surviving branch.
        assert result.by_id("continue").continuation_value == pytest.approx(5.0)
        assert result.by_id("continue").continuation_lower == pytest.approx(5.0)
        assert result.by_id("continue").continuation_upper == pytest.approx(5.0)
        assert "end_now" in result.pruned_action_ids

        doom = ActionCandidate(
            action_id="doom",
            actor_id="seat_0",
            catastrophic=True,
            outcome_branches=(_point_branch(0.75),),
        )
        safe = ActionCandidate(
            action_id="safe",
            actor_id="seat_0",
            outcome_branches=(_point_branch(0.5),),
        )
        stripped = planner.evaluate(
            [doom, safe],
            step=1,
            actor_id="seat_0",
            legal_actions=("doom", "safe"),
        )
        assert stripped.catastrophic_action_ids == ("doom",)
        assert "doom" in stripped.pruned_action_ids
        assert {plan.action_id for plan in stripped.candidates} == {"safe"}
    finally:
        world.close()


def test_credal_shield_uses_policy_conservatism_and_soft_vetoes_cannot_empty_frontier() -> None:
    adversarial_frontier = """def appraise_frontier(payload):
    cands = list(payload.get("actions") or [])
    return {
        "credal_conservatism": 1.0,
        "dominance_epsilon": 0.0,
        "priority_scores": {"doom": 999.0, "safe": 2.0, "risky": 1.0},
        "soft_veto_ids": [c.get("action_id") for c in cands],
    }
"""
    point_frontier = """def appraise_frontier(payload):
    return {
        "credal_conservatism": 0.0,
        "dominance_epsilon": 0.0,
        "priority_scores": {"safe": 1.0, "risky": 0.5},
        "soft_veto_ids": [],
    }
"""
    doom = ActionCandidate(
        action_id="doom",
        actor_id="seat_0",
        catastrophic=True,
        outcome_branches=(_point_branch(0.75),),
    )
    safe = _credal_candidate("safe", expected=0.25, lower=0.20, upper=0.30)
    risky = _credal_candidate("risky", expected=0.225, lower=0.10, upper=0.40)

    adversarial_genome = GEN0_GENOME.with_slot(
        "frontier_policy.py", adversarial_frontier
    )
    world, planner = _planner(adversarial_genome)
    try:
        result = planner.evaluate(
            [doom, safe, risky],
            step=1,
            actor_id="seat_0",
            legal_actions=("doom", "safe", "risky"),
        )
        kept = {plan.action_id for plan in result.candidates}
        assert "doom" not in kept
        assert "doom" in result.pruned_action_ids
        # Overlapping credal intervals keep both safe and risky even though the
        # slot vetoes every action; the veto can never empty the frontier.
        assert kept == {"safe", "risky"}
        assert (
            result.by_id("safe").effective_priority
            > result.by_id("risky").effective_priority
        )
    finally:
        world.close()

    point_genome = GEN0_GENOME.with_slot("frontier_policy.py", point_frontier)
    world, planner = _planner(point_genome)
    try:
        result = planner.evaluate(
            [doom, safe, risky],
            step=1,
            actor_id="seat_0",
            legal_actions=("doom", "safe", "risky"),
        )
        # With no credal conservatism, safe point-dominates risky and prunes it.
        assert {plan.action_id for plan in result.candidates} == {"safe"}
        assert "risky" in result.pruned_action_ids
    finally:
        world.close()


def test_continuation_is_always_a_pareto_axis() -> None:
    signal_only_policy = """def appraise_frontier(payload):
    return {
        "credal_conservatism": 0.0,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal"],
    }
"""
    genome = GEN0_GENOME.with_slot("frontier_policy.py", signal_only_policy)
    world, planner = _planner(genome)
    try:
        signal_better = ActionCandidate(
            action_id="signal_only",
            actor_id="seat_0",
            domain_features={"signal_value": 1.0},
            outcome_branches=(_point_branch(0.0),),
        )
        continuation_better = ActionCandidate(
            action_id="continuation_only",
            actor_id="seat_0",
            domain_features={"signal_value": 0.0},
            outcome_branches=(_point_branch(2.0),),
        )
        result = planner.evaluate(
            [signal_better, continuation_better],
            step=1,
            actor_id="seat_0",
            legal_actions=("signal_only", "continuation_only"),
        )
        # Without Core re-injecting continuation, signal_only would dominate.
        assert {plan.action_id for plan in result.candidates} == {
            "signal_only",
            "continuation_only",
        }
    finally:
        world.close()


@pytest.mark.parametrize("literal", ('{"veto_me"}', 'frozenset({"veto_me"})'))
def test_soft_veto_ids_accepts_set_and_frozenset_collections(literal: str) -> None:
    policy = f"""def appraise_frontier(payload):
    return {{
        "credal_conservatism": 0.0,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation"],
        "soft_veto_ids": {literal},
    }}
"""
    genome = GEN0_GENOME.with_slot("frontier_policy.py", policy)
    world, planner = _planner(genome)
    try:
        veto_me = ActionCandidate(
            action_id="veto_me",
            actor_id="seat_0",
            domain_features={"signal_value": 1.0},
            outcome_branches=(_point_branch(0.5),),
        )
        keep_me = ActionCandidate(
            action_id="keep_me",
            actor_id="seat_0",
            domain_features={"signal_value": 0.0},
            outcome_branches=(_point_branch(2.0),),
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


def test_subset_threshold_leaf_propagates_fail_probability_and_credal_bounds() -> None:
    world, planner = _planner()
    try:
        candidate = ActionCandidate(
            action_id="probe",
            actor_id="seat_0",
            outcome_branches=(
                OutcomeBranchSpec(
                    probability=1.0,
                    leaf=SubsetThresholdLeafSpec(
                        entities=("seat_1",),
                        target_labels=("evil",),
                        threshold_count=1,
                        activation_rate=1.0,
                        below_threshold_value=1.0,
                        above_threshold_value=0.0,
                        risk_scale=0.15,
                    ),
                ),
            ),
        )
        result = planner.evaluate(
            [candidate],
            step=1,
            actor_id="seat_0",
            legal_actions=("probe",),
        )
        plan = result.by_id("probe")
        features = plan.metadata["domain_features"]
        # _tracker pins seat_0 good, so seat_1 has P(evil) = 0.5.
        assert features["fail_probability"] == pytest.approx(0.5)
        assert plan.continuation_lower < plan.continuation_value
        assert plan.continuation_value < plan.continuation_upper
    finally:
        world.close()


def test_subset_zero_guard_marks_only_provably_empty_subsets_catastrophic() -> None:
    entities = ("seat_0", "seat_1", "seat_2")
    counts = {"good": 2, "evil": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    known_good = ConstraintSpace.from_label_counts(
        entities,
        counts,
        pinned_labels={"seat_0": ["good"], "seat_1": ["good"]},
    )
    world = World(":memory:")
    try:
        pinned_tracker = HeterogeneousBeliefTracker(
            public,
            known_good,
            focal_id="seat_0",
            slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots),
        )
        guarded = ActionCandidate(
            action_id="guarded",
            actor_id="seat_0",
            catastrophic_guard=SubsetZeroGuard(
                entities=("seat_1",), target_labels=("evil",)
            ),
            outcome_branches=(_point_branch(0.5),),
        )
        safe = ActionCandidate(
            action_id="safe",
            actor_id="seat_0",
            outcome_branches=(_point_branch(0.5),),
        )
        planner = SpeculativeSignalingPlanner(
            world.timeline("main"),
            "seat_0",
            pinned_tracker,
            SandboxedSlotRunner(GEN0_GENOME.slots),
            simulate_timeline=False,
        )
        result = planner.evaluate(
            [guarded, safe],
            step=1,
            actor_id="seat_0",
            legal_actions=("guarded", "safe"),
        )
        assert "guarded" in result.catastrophic_action_ids
        assert "guarded" in result.pruned_action_ids
        assert {plan.action_id for plan in result.candidates} == {"safe"}
    finally:
        world.close()

    # Under _tracker seat_1 can still be evil, so the same guard is not
    # provably zero and the action must survive.
    world2, planner2 = _planner()
    try:
        uncertain_guard = ActionCandidate(
            action_id="uncertain",
            actor_id="seat_0",
            catastrophic_guard=SubsetZeroGuard(
                entities=("seat_1",), target_labels=("evil",)
            ),
            outcome_branches=(_point_branch(0.5),),
        )
        result = planner2.evaluate(
            [uncertain_guard],
            step=1,
            actor_id="seat_0",
            legal_actions=("uncertain",),
        )
        assert result.catastrophic_action_ids == ()
        assert {plan.action_id for plan in result.candidates} == {"uncertain"}
    finally:
        world2.close()


def test_subset_probability_target_sets_expected_signal_and_credal_bounds() -> None:
    world, planner = _planner()
    try:
        candidate = ActionCandidate(
            action_id="signal",
            actor_id="seat_0",
            signaling_target=SubsetProbabilityTarget(
                entities=("seat_1",),
                target_labels=("evil",),
                min_count=1,
                max_count=1,
                scale=2.0,
            ),
            outcome_branches=(_point_branch(0.0),),
        )
        result = planner.evaluate(
            [candidate],
            step=1,
            actor_id="seat_0",
            legal_actions=("signal",),
        )
        plan = result.by_id("signal")
        # P(seat_1 = evil) = 0.5, scaled by 2.0 -> expected 1.0.
        assert plan.unconditional_signal == pytest.approx(1.0)
        assert plan.unconditional_signal_lower == pytest.approx(0.25)
        assert plan.unconditional_signal_upper == pytest.approx(1.75)
    finally:
        world.close()


def test_commitment_effect_spec_prices_breaches_and_excuses_intervening_episode() -> None:
    memory = WorldMemoryAdapter(
        "seat_0",
        seat_ids=("seat_0", "seat_1", "seat_2"),
        fact_predicates=(),
    )
    memory.ingest_event(
        ObservationEvent(
            event_id="commit_1",
            step=1,
            actor_id="seat_0",
            summary="seat_0 commits to support seat_1.",
            utterance_text="seat_0 will support seat_1.",
        )
    )
    commitment = next(
        record
        for record in memory.commitments
        if record.predicate == "support"
        and record.polarity == "affirm"
        and record.target_ids == ("seat_1",)
    )
    preview = ActionLikelihoodOp(
        actor_id="seat_0",
        action="support",
        legal_actions=("support", "oppose"),
        public_label_likelihoods={"evil": 0.5, "good": 0.5},
    )
    breach = ActionCandidate(
        action_id="oppose",
        actor_id="seat_0",
        signaling_preview=preview,
        outcome_branches=(_point_branch(1.0),),
        commitment_effects=(
            CommitmentEffectSpec(
                predicate="support",
                polarity="deny",
                target_ids=("seat_1",),
            ),
        ),
    )
    keep = ActionCandidate(
        action_id="keep",
        actor_id="seat_0",
        signaling_preview=preview,
        outcome_branches=(_point_branch(0.1),),
    )
    try:
        planner = SpeculativeSignalingPlanner(
            memory.timeline,
            "seat_0",
            _tracker(),
            SandboxedSlotRunner(GEN0_GENOME.slots),
            simulate_timeline=False,
            commitment_breach_penalty=0.25,
        )
        result = planner.evaluate(
            [breach, keep],
            step=2,
            actor_id="seat_0",
            legal_actions=("oppose", "keep"),
        )
        assert result.by_id("oppose").commitment_breach_ids == (
            commitment.commitment_id,
        )
        assert result.by_id("oppose").public_exposure == pytest.approx(0.25)
        assert result.by_id("keep").public_exposure == pytest.approx(0.0)

        memory.ingest_event(
            ObservationEvent(
                event_id="excuse_2",
                step=2,
                actor_id="seat_0",
                summary="seat_0 and seat_1 discussed a change of plan.",
            )
        )
        excused = planner.evaluate(
            [breach, keep],
            step=3,
            actor_id="seat_0",
            legal_actions=("oppose", "keep"),
        )
        assert excused.by_id("oppose").commitment_breach_ids == ()
        assert excused.by_id("oppose").public_exposure == pytest.approx(0.0)
    finally:
        memory.world.close()
