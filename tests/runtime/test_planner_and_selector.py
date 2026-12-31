from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from canonarc import World
from canonarc.tom import ConstraintSpace

from counterarc.core.channels import ChannelSpec, StageSpec, TurnDecision
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    CommitmentEffectSpec,
    CredalLeafSpec,
    EpistemicSeed,
    GroupSpaceSpec,
    ObservationEvent,
    OutcomeBranchSpec,
    PointLeafSpec,
    SubsetProbabilityTarget,
    SubsetThresholdLeafSpec,
    SubsetZeroGuard,
)
from counterarc.core.genome import HarnessGenome, canonical_genome_hash
from counterarc.core.llm import LLMClient
from counterarc.core.ports import (
    BaseParticipantMixin,
    TurnContext,
)
from counterarc.core.qbr import quantal_frontier_distribution
from counterarc.core.sandbox import (
    SandboxedSlotRunner,
)
from counterarc.plugins.leduc.env import LeducEnvPlugin
from counterarc.plugins.leduc.nash_eval import extract_leduc_prefix_policy
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.memory import WorldMemoryAdapter
from counterarc.runtime.planner import (
    PlannedAction,
    PlanningResult,
    SpeculativeSignalingPlanner,
)
from counterarc.runtime.schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GEN0_GENOME,
)
from counterarc.runtime.selector import FrontierActionSelector
from counterarc.runtime.tom import (
    HeterogeneousBeliefTracker,
)
from counterarc.runtime.tom.tracker import ManagedBeliefSpace, _ActionHistoryLedger
from counterarc.suite.evaluator import MatchEvaluator
from tests.conftest import ToyEnv


def test_terminal_utility_and_terminal_risk_fold_without_calling_leaf_slot() -> None:
    exploding = GEN0_GENOME.with_slot(
        "leaf_evaluator.py",
        "def score_nonterminal_leaf(payload):\n"
        "    if payload.get('outcome') == 'term_loss':\n"
        "        raise RuntimeError('must not evaluate terminal branch')\n"
        "    return payload['value']\n",
    )
    space = ConstraintSpace.from_label_counts(("p0", "p1"), {"a": 1, "b": 1})
    tracker = HeterogeneousBeliefTracker(
        space, space.copy(), focal_id="p0", slot_runner=SandboxedSlotRunner(exploding.slots)
    )
    world = World(":memory:")
    try:
        planner = SpeculativeSignalingPlanner(
            world.timeline("main"),
            "p0",
            tracker,
            SandboxedSlotRunner(exploding.slots),
        )
        mixed = ActionCandidate(
            action_id="mixed",
            actor_id="p0",
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="term_loss",
                    probability=0.5,
                    terminal=True,
                    terminal_utility=-0.8,
                    leaf=PointLeafSpec(value=999.0, risk=0.9, confidence=1.0, terminal=True),
                ),
                OutcomeBranchSpec(
                    outcome="keep_going",
                    probability=0.5,
                    terminal=False,
                    leaf=PointLeafSpec(value=1.2, risk=0.1, confidence=0.8),
                ),
            ),
        )
        term_action = ActionCandidate(
            action_id="end_now",
            actor_id="p0",
            terminal=True,
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="term_loss",
                    probability=1.0,
                    terminal=True,
                    terminal_utility=0.25,
                    leaf=PointLeafSpec(value=999.0, risk=0.6, confidence=0.9, terminal=True),
                ),
            ),
        )
        res = planner.evaluate([mixed, term_action], step=1, actor_id="p0")
        m = res.by_id("mixed")
        assert m.continuation_value == pytest.approx(0.5 * (-0.8) + 0.5 * 1.2)
        assert m.expected_risk == pytest.approx(0.5 * 0.9 + 0.5 * 0.1)
        assert m.expected_confidence == pytest.approx(0.5 * 1.0 + 0.5 * 0.8)
        t = res.by_id("end_now")
        assert t.continuation_value == pytest.approx(0.25)
        assert t.expected_risk == pytest.approx(0.6)
    finally:
        world.close()

def test_terminal_credal_leaf_preserves_utility_interval() -> None:
    space = ConstraintSpace.from_label_counts(("p0", "p1"), {"a": 1, "b": 1})
    tracker = HeterogeneousBeliefTracker(
        space, space.copy(), focal_id="p0", slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots)
    )
    world = World(":memory:")
    try:
        planner = SpeculativeSignalingPlanner(
            world.timeline("main"),
            "p0",
            tracker,
            SandboxedSlotRunner(GEN0_GENOME.slots),
        )
        credal_term = CredalLeafSpec(
            lower=PointLeafSpec(value=0.0, risk=0.4, confidence=0.6, terminal=True, terminal_utility=-0.5),
            expected=PointLeafSpec(value=0.0, risk=0.2, confidence=0.8, terminal=True, terminal_utility=0.2),
            upper=PointLeafSpec(value=0.0, risk=0.1, confidence=0.9, terminal=True, terminal_utility=0.8),
        )
        term_action = ActionCandidate(
            action_id="credal_end",
            actor_id="p0",
            terminal=True,
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="terminal",
                    probability=1.0,
                    terminal=True,
                    leaf=credal_term,
                ),
            ),
        )
        mixed_action = ActionCandidate(
            action_id="credal_mixed",
            actor_id="p0",
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="terminal",
                    probability=0.5,
                    terminal=True,
                    leaf=credal_term,
                ),
                OutcomeBranchSpec(
                    outcome="continue",
                    probability=0.5,
                    terminal=False,
                    leaf=PointLeafSpec(value=1.0, risk=0.0, confidence=1.0),
                ),
            ),
        )
        res = planner.evaluate([term_action, mixed_action], step=1, actor_id="p0")
        t = res.by_id("credal_end")
        assert t.continuation_value == pytest.approx(0.2)
        assert t.continuation_lower == pytest.approx(-0.5)
        assert t.continuation_upper == pytest.approx(0.8)
        m = res.by_id("credal_mixed")
        assert m.continuation_value == pytest.approx(0.5 * 0.2 + 0.5 * 1.0)
        assert m.continuation_lower == pytest.approx(0.5 * (-0.5) + 0.5 * 1.0)
        assert m.continuation_upper == pytest.approx(0.5 * 0.8 + 0.5 * 1.0)
    finally:
        world.close()

def _tracker(
    genome: HarnessGenome = GEN0_GENOME,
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
    genome: HarnessGenome = GEN0_GENOME,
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
            active_commitments_provider=memory.active_commitments,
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

def _make_space(
    entities: tuple[str, ...],
    labels: tuple[str, ...],
    rows: list[list[int]],
    weights: list[float] | None = None,
) -> ConstraintSpace:
    assignments = [
        {entity: labels[col] for entity, col in zip(entities, row, strict=True)}
        for row in rows
    ]
    return ConstraintSpace(
        entities=entities,
        labels=labels,
        assignments=assignments,
        prior_weights=weights,
    )

def _runner() -> SandboxedSlotRunner:
    return SandboxedSlotRunner(
        GEN0_GENOME.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )

def test_gen0_canonical_hash_unchanged() -> None:
    assert (
        canonical_genome_hash(GEN0_GENOME)
        == "b0435c9c04a4201939c5a3e461d5e7570576f41ebc85594867fd43178f61a950"
    )

def test_selector_planning_text_formats_credal_intervals_and_voi() -> None:
    memory = WorldMemoryAdapter("p0", seat_ids=("p0", "p1"))
    selector = FrontierActionSelector(
        memory=memory,
        focal_id="p0",
        genome=GEN0_GENOME,
        client=LLMClient(provider="stub"),
        planner=None,
        coordinator=None,
        use_llm_for_actions=False,
    )
    wide = PlannedAction(
        action_id="probe",
        actor_id="p0",
        label="Probe",
        unconditional_signal=-0.050,
        unconditional_signal_lower=-0.100,
        unconditional_signal_upper=0.000,
        public_exposure=0.050,
        continuation_value=0.510,
        continuation_lower=0.400,
        continuation_upper=0.620,
        total_value=0.460,
        expected_info_gain=0.123,
    )
    point = PlannedAction(
        action_id="fold",
        actor_id="p0",
        label="Fold",
        unconditional_signal=0.000,
        public_exposure=0.000,
        continuation_value=0.500,
        total_value=0.500,
        expected_info_gain=0.0,
    )
    planning = PlanningResult(
        candidates=(wide, point),
        pruned_action_ids=(),
        posteriors={},
        all_candidates=(wide, point),
    )

    for advisory in (False, True):
        rendered = selector._planning_text(planning, advisory=advisory)
        assert "signal=-0.050 [-0.100, 0.000]" in rendered
        assert "continuation=0.510 [0.400, 0.620]" in rendered
        assert "vo_info=0.123" in rendered
        assert "signal=0.000, continuation=0.500," in rendered
        fold_line = next(line for line in rendered.splitlines() if line.startswith("- fold:"))
        assert "[" not in fold_line
        assert "vo_info=" not in fold_line

def test_prior_predictive_surprisal_scale_invariant_and_turn1() -> None:
    space = _make_space(
        entities=("p0", "p1"),
        labels=("alpha", "beta"),
        rows=[[0, 1], [1, 0]],
        weights=[0.9, 0.1],
    )
    tracker = HeterogeneousBeliefTracker(
        space,
        space,
        focal_id="p0",
        slot_runner=_runner(),
        actor_ids=("p0", "p1"),
    )
    ledger = _ActionHistoryLedger()
    managed = ManagedBeliefSpace(
        space_id="focal",
        space_kind="focal",
        observer_id="p0",
        space=tracker.focal_space,
        states=dict(tracker.actor_states),
        ledger=ledger,
    )
    obs_1x = ActionLikelihoodOp(
        actor_id="p0",
        action="bold",
        legal_actions=("bold", "pass"),
        strategic_label_likelihoods={"alpha": 0.05, "beta": 0.80},
    )
    obs_10x = ActionLikelihoodOp(
        actor_id="p0",
        action="bold",
        legal_actions=("bold", "pass"),
        strategic_label_likelihoods={"alpha": 0.50, "beta": 8.00},
    )
    p1 = tracker._modulation_payload(obs_1x, managed)
    p10 = tracker._modulation_payload(obs_10x, managed)
    assert p1["prior_plausibility"] == pytest.approx(p10["prior_plausibility"])
    assert p1["prior_surprise"] == pytest.approx(p10["prior_surprise"])
    assert p1["prior_surprise"] > 0.7
    # Turn-1 (table_total == 0) table_surprise equals prior_surprise.
    assert p1["table_surprise"] == pytest.approx(p1["prior_surprise"])
    assert p1["actor_frequency_excess"] == 0.0

def test_public_modulation_payload_zero_leak_across_focal_secrets() -> None:
    preset_a = {
        "variant": "standard",
        "num_players": 2,
        "hands": ["SJ", "HQ"],
        "public_card": "SK",
        "small_blind_player": 0,
        "seed": 1,
    }
    preset_b = {
        "variant": "standard",
        "num_players": 2,
        "hands": ["SK", "HQ"],
        "public_card": "SJ",
        "small_blind_player": 0,
        "seed": 1,
    }
    env_a = LeducEnvPlugin(preset_a)
    env_b = LeducEnvPlugin(preset_b)
    seed_a = env_a.epistemic_seed("player_0")
    seed_b = env_b.epistemic_seed("player_0")
    assert isinstance(seed_a.public_space, ConstraintSpace)
    assert isinstance(seed_a.focal_space, ConstraintSpace)
    assert isinstance(seed_b.public_space, ConstraintSpace)
    assert isinstance(seed_b.focal_space, ConstraintSpace)

    t_a = HeterogeneousBeliefTracker(
        seed_a.public_space,
        seed_a.focal_space,
        focal_id="player_0",
        slot_runner=_runner(),
        actor_ids=("player_0", "player_1"),
    )
    t_b = HeterogeneousBeliefTracker(
        seed_b.public_space,
        seed_b.focal_space,
        focal_id="player_0",
        slot_runner=_runner(),
        actor_ids=("player_0", "player_1"),
    )
    obs = ActionLikelihoodOp(
        actor_id="player_0",
        action="raise",
        legal_actions=("fold", "call", "raise"),
        public_label_likelihoods={
            label: 0.7 if label.endswith("K") else 0.3
            for label in seed_a.public_space.labels
        },
    )
    ledger = _ActionHistoryLedger()
    ma = ManagedBeliefSpace(
        space_id="public",
        space_kind="public",
        observer_id="player_0",
        space=t_a.public_space,
        states=dict(t_a.actor_states),
        ledger=ledger,
    )
    mb = ManagedBeliefSpace(
        space_id="public",
        space_kind="public",
        observer_id="player_0",
        space=t_b.public_space,
        states=dict(t_b.actor_states),
        ledger=ledger,
    )
    pa = t_a._modulation_payload(obs, ma)
    pb = t_b._modulation_payload(obs, mb)
    assert pa == pb

def test_quantal_frontier_distribution_strict_dominance_and_tie_mixing() -> None:
    # Strict dominance: gap > 2 * tau -> exact 1-hot.
    strict = quantal_frontier_distribution(
        {"a": 0.90, "b": 0.60},
        {"a": (0.85, 0.95), "b": (0.55, 0.65)},
        tau=0.045,
        anchor_id="a",
    )
    assert strict == {"a": 1.0}

    # Genuine credal tie: overlapping intervals within tau -> smooth mix.
    mixed = quantal_frontier_distribution(
        {"a": 0.52, "b": 0.50, "c": 0.10},
        {"a": (0.42, 0.62), "b": (0.40, 0.60), "c": (0.05, 0.15)},
        tau=0.045,
        anchor_id="a",
    )
    assert set(mixed.keys()) == {"a", "b"}
    assert sum(mixed.values()) == pytest.approx(1.0)
    assert 0.5 < mixed["a"] < 1.0
    assert 0.0 < mixed["b"] < 0.5
    assert "c" not in mixed

def test_agent_fork_preserves_mix_config_and_reproduces_sample() -> None:
    preset = {
        "variant": "standard",
        "num_players": 2,
        "hands": ["SJ", "HQ"],
        "public_card": "SK",
        "small_blind_player": 0,
        "seed": 7,
    }
    env = LeducEnvPlugin(preset)
    agent = CounterArcAgent(
        "player_0",
        genome=GEN0_GENOME,
        client=LLMClient(provider="stub"),
        seat_ids=env.participants(),
        use_llm_for_actions=False,
        frontier_mix_tau=0.045,
        mix_seed=42,
    )
    agent.initialize_epistemics(env.epistemic_seed("player_0"))
    agent.observe(
        tuple(
            ev
            for ev in env.initial_observations()
            if ev.scope == "public" or "player_0" in ev.group_members
        )
    )
    forked = agent.fork()
    assert forked.frontier_mix_tau == pytest.approx(0.045)
    assert forked.mix_seed == 42

    stage = env.current_stage()
    assert stage is not None
    legal = env.legal_actions("player_0", stage, belief_view=agent.belief_view())
    ctx = TurnContext(step=stage.step, participants=env.participants())
    d1 = agent.decide(stage, legal, context=ctx)
    d2 = forked.decide(stage, legal, context=ctx)
    assert d1.action_id == d2.action_id
    dist = d1.metadata["action_distribution"]
    assert isinstance(dist, dict)
    assert sum(dist.values()) == pytest.approx(1.0)
    assert d1.action_id in dist

def test_extract_leduc_prefix_policy_reads_mixed_action_distribution() -> None:
    class _MixedStubAgent(BaseParticipantMixin):
        def __init__(self, seat_id: str) -> None:
            self.participant_id = seat_id
            self.seat_id = seat_id
            self.client = LLMClient(provider="stub")

        def observe(self, events: Sequence[ObservationEvent]) -> None:
            _ = events

        def decide(
            self,
            stage: StageSpec,
            legal_actions: Sequence[ActionCandidate],
            *,
            context: TurnContext,
        ) -> TurnDecision:
            _ = context
            ids = {c.action_id for c in legal_actions}
            if {"call", "raise"}.issubset(ids):
                dist = {"call": 0.4, "raise": 0.6}
                chosen = "raise"
            elif {"fold", "check"}.issubset(ids):
                dist = {"fold": 0.3, "check": 0.7}
                chosen = "check"
            else:
                chosen = legal_actions[0].action_id
                dist = {chosen: 1.0}
            return TurnDecision(
                actor_id=self.seat_id,
                stage_id=stage.stage_id,
                action_id=chosen,
                metadata={"action_distribution": dist},
            )

    policy = extract_leduc_prefix_policy(lambda _env, seat: _MixedStubAgent(seat))
    # Root SB opening infoset has legal actions {"fold", "call", "raise"}.
    root_entry = policy["SB|J|_|"]
    assert root_entry["call"] == pytest.approx(0.4)
    assert root_entry["raise"] == pytest.approx(0.6)
    assert root_entry["fold"] == pytest.approx(0.0)

def test_expected_info_gain_zero_for_terminal_and_pinned_focal_space() -> None:
    uncertain = _make_space(
        entities=("p0", "p1", "p2"),
        labels=("evil", "good"),
        rows=[[1, 0, 1], [1, 1, 0]],
        weights=[0.5, 0.5],
    )
    pinned = _make_space(
        entities=("p0", "p1", "p2"),
        labels=("evil", "good"),
        rows=[[1, 0, 1]],
        weights=[1.0],
    )
    runner = _runner()
    t_unc = HeterogeneousBeliefTracker(
        uncertain, uncertain, focal_id="p0", slot_runner=runner, actor_ids=("p0", "p1", "p2")
    )
    t_pin = HeterogeneousBeliefTracker(
        uncertain, pinned, focal_id="p0", slot_runner=runner, actor_ids=("p0", "p1", "p2")
    )
    p_unc = SpeculativeSignalingPlanner(None, "p0", t_unc, runner)
    p_pin = SpeculativeSignalingPlanner(None, "p0", t_pin, runner)

    split_leaf = SubsetThresholdLeafSpec(
        entities=("p1",),
        target_labels=("evil",),
        threshold_count=1,
        activation_rate=1.0,
        below_threshold_value=0.8,
        above_threshold_value=0.2,
    )
    split_cand = ActionCandidate(
        action_id="split_test",
        actor_id="p0",
        label="Split test",
        outcome_branches=(OutcomeBranchSpec(outcome="resolve", probability=1.0, leaf=split_leaf),),
    )
    term_cand = ActionCandidate(
        action_id="terminal_test",
        actor_id="p0",
        label="Terminal",
        terminal=True,
        outcome_branches=(
            OutcomeBranchSpec(outcome="end", probability=1.0, terminal=True, leaf=split_leaf),
        ),
    )
    all_term_branches = ActionCandidate(
        action_id="all_term_branches",
        actor_id="p0",
        label="All terminal branches",
        terminal=False,
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="end",
                probability=1.0,
                terminal=True,
                leaf=PointLeafSpec(value=0.5, terminal=True),
            ),
        ),
    )

    res_unc = p_unc.evaluate((split_cand, term_cand, all_term_branches), step=1)
    assert res_unc.by_id("split_test").expected_info_gain > 0.0
    assert (
        res_unc.by_id("split_test").frontier_candidate()["expected_info_gain"]
        == pytest.approx(res_unc.by_id("split_test").expected_info_gain)
    )
    assert res_unc.by_id("terminal_test").expected_info_gain == 0.0
    assert res_unc.by_id("all_term_branches").expected_info_gain == 0.0

    # Pinned focal space (e.g., Merlin) has focal_entropy == 0.0 -> VoI == 0.0.
    res_pin = p_pin.evaluate((split_cand,), step=1)
    assert res_pin.by_id("split_test").expected_info_gain == 0.0

def test_expected_info_gain_breaks_exact_ev_tie() -> None:
    uncertain = _make_space(
        entities=("p0", "p1"),
        labels=("evil", "good"),
        rows=[[1, 0], [1, 1]],
        weights=[0.5, 0.5],
    )
    runner = _runner()
    tracker = HeterogeneousBeliefTracker(
        uncertain, uncertain, focal_id="p0", slot_runner=runner, actor_ids=("p0", "p1")
    )
    planner = SpeculativeSignalingPlanner(None, "p0", tracker, runner, voi_weight=0.04)

    flat_cand = ActionCandidate(
        action_id="flat",
        actor_id="p0",
        label="Flat",
        domain_features={"signal_value": 0.0},
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="stay",
                probability=1.0,
                leaf=CredalLeafSpec(
                    expected=PointLeafSpec(value=0.5),
                    lower=PointLeafSpec(value=0.4),
                    upper=PointLeafSpec(value=0.6),
                ),
            ),
        ),
    )
    probe_cand = ActionCandidate(
        action_id="probe",
        actor_id="p0",
        label="Probe",
        domain_features={"signal_value": 0.0},
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="resp_a",
                probability=0.5,
                leaf=PointLeafSpec(value=0.5),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="resp_a",
                    legal_actions=("resp_a", "resp_b"),
                    public_label_likelihoods={"evil": 0.9, "good": 0.1},
                ),
            ),
            OutcomeBranchSpec(
                outcome="resp_b",
                probability=0.5,
                leaf=PointLeafSpec(value=0.5),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="resp_b",
                    legal_actions=("resp_a", "resp_b"),
                    public_label_likelihoods={"evil": 0.1, "good": 0.9},
                ),
            ),
        ),
    )
    res = planner.evaluate((flat_cand, probe_cand), step=1)
    assert res.by_id("probe").expected_info_gain > 0.0
    assert res.by_id("flat").expected_info_gain == 0.0
    assert res.by_id("probe").effective_priority > res.by_id("flat").effective_priority

def test_leduc_round0_probe_raise_has_positive_voi_and_zero_leak() -> None:
    def _plan_root(opp_card: str) -> PlanningResult:
        env = LeducEnvPlugin(
            {
                "variant": "standard",
                "num_players": 2,
                "hands": ["SJ", opp_card],
                "public_card": "SK",
                "small_blind_player": 0,
                "seed": 0,
            }
        )
        agent = CounterArcAgent(
            "player_0",
            genome=GEN0_GENOME,
            client=LLMClient(provider="stub"),
            seat_ids=env.participants(),
            use_llm_for_actions=False,
        )
        agent.initialize_epistemics(env.epistemic_seed("player_0"))
        agent.observe(
            tuple(
                ev
                for ev in env.initial_observations()
                if ev.scope == "public" or "player_0" in ev.group_members
            )
        )
        stage = env.current_stage()
        assert stage is not None
        legal = env.legal_actions("player_0", stage, belief_view=agent.belief_view())
        assert agent.planner is not None
        return agent.planner.evaluate(legal, step=stage.step, actor_id="player_0")

    res_hq = _plan_root("HQ")
    res_hj = _plan_root("HJ")
    raise_hq = res_hq.by_id("raise")
    raise_hj = res_hj.by_id("raise")
    assert raise_hq.expected_info_gain > 0.0
    assert raise_hq.expected_info_gain == pytest.approx(raise_hj.expected_info_gain)
    assert res_hq.by_id("call").expected_info_gain == 0.0
    assert res_hq.by_id("fold").expected_info_gain == 0.0

    # Round-1 closing call/check must have expected_info_gain == 0.0.
    r1_env = LeducEnvPlugin(
        {
            "variant": "standard",
            "num_players": 2,
            "hands": ["SJ", "HQ"],
            "public_card": "SK",
            "small_blind_player": 0,
            "seed": 0,
        }
    )
    for aid in ("call", "check"):
        st = r1_env.current_stage()
        assert st is not None
        r1_env.apply(
            (TurnDecision(actor_id=str(st.actor_ids[0]), stage_id=st.stage_id, action_id=aid),)
        )
    r1_agent = CounterArcAgent(
        "player_1",
        genome=GEN0_GENOME,
        client=LLMClient(provider="stub"),
        seat_ids=r1_env.participants(),
        use_llm_for_actions=False,
    )
    r1_agent.initialize_epistemics(r1_env.epistemic_seed("player_1"))
    r1_st = r1_env.current_stage()
    assert r1_st is not None
    r1_legal = r1_env.legal_actions("player_1", r1_st, belief_view=r1_agent.belief_view())
    assert r1_agent.planner is not None
    r1_res = r1_agent.planner.evaluate(r1_legal, step=r1_st.step, actor_id="player_1")
    for plan in r1_res.all_candidates:
        assert plan.expected_info_gain == 0.0

def test_suite_counterarc_agent_uses_per_deal_seed_for_mix_seed() -> None:
    from counterarc.suite.registry import PluginRegistry

    package = PluginRegistry().get("leduc")
    suite = MatchEvaluator(
        package,
        client=LLMClient(provider="stub"),
        seed=0,
        use_llm_for_actions=False,
        frontier_mix_tau=0.045,
    )
    env = LeducEnvPlugin(
        {
            "variant": "standard",
            "num_players": 2,
            "hands": ["SJ", "HQ"],
            "public_card": "SK",
            "small_blind_player": 0,
            "seed": 0,
        }
    )
    a0 = suite.build_agent(env, "player_0", GEN0_GENOME, seed=10)
    a1 = suite.build_agent(env, "player_0", GEN0_GENOME, seed=11)
    assert a0.mix_seed == 10
    assert a1.mix_seed == 11

def test_selector_no_alphabetical_anchor_tilt_without_llm() -> None:
    class _StubTracker:
        def entropies(self) -> dict[str, float]:
            return {"public": 0.5, "focal": 0.5}

        def posterior(self, space: str) -> dict[str, dict[str, float]]:
            _ = space
            return {}

        def group_space_ids(self) -> tuple[str, ...]:
            return ()

    class _FixedPlanner:
        def __init__(self, planning: PlanningResult) -> None:
            self._planning = planning
            self.tracker = _StubTracker()

        def evaluate(self, *args: object, **kwargs: object) -> PlanningResult:
            _ = (args, kwargs)
            return self._planning

    p_call = PlannedAction(
        action_id="call",
        actor_id="p0",
        label="Call",
        unconditional_signal=0.0,
        public_exposure=0.0,
        continuation_value=0.50,
        continuation_lower=0.40,
        continuation_upper=0.60,
        total_value=0.50,
        priority_score=0.50,
    )
    p_raise = PlannedAction(
        action_id="raise",
        actor_id="p0",
        label="Raise",
        unconditional_signal=0.0,
        public_exposure=0.0,
        continuation_value=0.50,
        continuation_lower=0.40,
        continuation_upper=0.60,
        total_value=0.50,
        priority_score=0.50,
    )
    planning = PlanningResult(
        candidates=(p_call, p_raise),
        pruned_action_ids=(),
        posteriors={},
        all_candidates=(p_call, p_raise),
    )
    selector = FrontierActionSelector(
        memory=WorldMemoryAdapter("p0", seat_ids=("p0", "p1")),
        focal_id="p0",
        genome=GEN0_GENOME,
        client=LLMClient(provider="stub"),
        planner=_FixedPlanner(planning),  # type: ignore[arg-type]
        coordinator=None,
        use_llm_for_actions=False,
        frontier_mix_tau=0.045,
        mix_seed=0,
    )
    stage = StageSpec(stage_id="bet", kind="sequential", step=1, actor_ids=("p0",))
    legal = (
        ActionCandidate(action_id="call", actor_id="p0", label="Call"),
        ActionCandidate(action_id="raise", actor_id="p0", label="Raise"),
    )
    res = selector.select(stage, legal, TurnContext(step=1, participants=("p0", "p1")))
    assert res.used_llm is False
    assert res.action_distribution["call"] == pytest.approx(0.5)
    assert res.action_distribution["raise"] == pytest.approx(0.5)

def test_voi_bonus_not_double_counted_in_total_value_or_frontier_policy() -> None:
    uncertain = _make_space(
        entities=("p0", "p1"),
        labels=("evil", "good"),
        rows=[[1, 0], [1, 1]],
        weights=[0.5, 0.5],
    )
    probe_cand = ActionCandidate(
        action_id="probe",
        actor_id="p0",
        label="Probe",
        domain_features={"signal_value": 0.0},
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="fold_end",
                probability=0.5,
                terminal=True,
                terminal_utility=0.5,
                leaf=PointLeafSpec(value=0.5, terminal=True),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="fold",
                    legal_actions=("fold", "call"),
                    public_label_likelihoods={"evil": 0.9, "good": 0.1},
                ),
            ),
            OutcomeBranchSpec(
                outcome="continue",
                probability=0.5,
                terminal=False,
                leaf=PointLeafSpec(value=0.5),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="call",
                    legal_actions=("fold", "call"),
                    public_label_likelihoods={"evil": 0.1, "good": 0.9},
                ),
            ),
        ),
    )

    # 1. Mixed terminal+nonterminal observation_op branches still yield positive VoI.
    # 2. total_value stays pure (signal + continuation) while GEN0 priority adds voi_bonus once.
    r_gen0 = _runner()
    t_gen0 = HeterogeneousBeliefTracker(
        uncertain, uncertain, focal_id="p0", slot_runner=r_gen0, actor_ids=("p0", "p1")
    )
    p_gen0 = SpeculativeSignalingPlanner(None, "p0", t_gen0, r_gen0, voi_weight=0.04)
    res_gen0 = p_gen0.evaluate((probe_cand,), step=1).by_id("probe")
    focal_ent = float(t_gen0.entropies()["focal"])
    expected_bonus = 0.04 * focal_ent * res_gen0.expected_info_gain
    assert res_gen0.expected_info_gain > 0.0
    assert res_gen0.total_value == pytest.approx(
        res_gen0.unconditional_signal + res_gen0.continuation_value
    )
    assert res_gen0.effective_priority == pytest.approx(res_gen0.total_value + expected_bonus)

    # 3. Evolved frontier_policy referencing expected_info_gain does not get double-counted.
    custom_slots = dict(GEN0_GENOME.slots)
    custom_slots["frontier_policy.py"] = """
def appraise_frontier(payload):
    scores = {
        a["action_id"]: a["total_value"] + 0.02 * a["expected_info_gain"]
        for a in payload["actions"]
    }
    return {
        "credal_conservatism": 0.5,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": 1.0,
        "protect_top_priority": False,
        "priority_scores": scores,
        "soft_veto_ids": [],
    }
"""
    r_custom = SandboxedSlotRunner(
        custom_slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    t_custom = HeterogeneousBeliefTracker(
        uncertain, uncertain, focal_id="p0", slot_runner=r_custom, actor_ids=("p0", "p1")
    )
    p_custom = SpeculativeSignalingPlanner(None, "p0", t_custom, r_custom, voi_weight=0.04)
    res_custom = p_custom.evaluate((probe_cand,), step=1).by_id("probe")
    assert res_custom.effective_priority == pytest.approx(
        res_custom.total_value + 0.02 * res_custom.expected_info_gain
    )

    # 4. Evolved frontier_policy reusing total_value gets voi_bonus exactly once.
    tv_slots = dict(GEN0_GENOME.slots)
    tv_slots["frontier_policy.py"] = """
def appraise_frontier(payload):
    scores = {a["action_id"]: a["total_value"] for a in payload["actions"]}
    return {
        "credal_conservatism": 0.5,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": 1.0,
        "protect_top_priority": False,
        "priority_scores": scores,
        "soft_veto_ids": [],
    }
"""
    r_tv = SandboxedSlotRunner(
        tv_slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    t_tv = HeterogeneousBeliefTracker(
        uncertain, uncertain, focal_id="p0", slot_runner=r_tv, actor_ids=("p0", "p1")
    )
    p_tv = SpeculativeSignalingPlanner(None, "p0", t_tv, r_tv, voi_weight=0.04)
    res_tv = p_tv.evaluate((probe_cand,), step=1).by_id("probe")
    assert res_tv.effective_priority == pytest.approx(res_tv.total_value + expected_bonus)

def test_speech_best_of_n_breaks_ties_away_from_prior_trigrams() -> None:
    from counterarc.core.llm import LLMClient
    from counterarc.runtime.memory import WorldMemoryAdapter
    from counterarc.runtime.speech import VerifiedSpeechPipeline

    memory = WorldMemoryAdapter("p0", seat_ids=("p0", "p1", "p2"))
    pipeline = VerifiedSpeechPipeline(
        memory,
        focal_id="p0",
        genome=GEN0_GENOME,
        client=LLMClient(provider="stub"),
        best_of_n=2,
    )
    prior_text = "We should approve the proposed team of p0 and p1 this round."
    pipeline.generate(1, stage_id="discuss_1", candidates=[prior_text])

    repeated_text = "We should approve the proposed team of p0 and p1 right now."
    fresh_text = "Backing p0 alongside p1 gives our side the cleanest path forward."
    outcome = pipeline.generate(
        2,
        stage_id="discuss_2",
        candidates=[repeated_text, fresh_text],
    )
    assert outcome.text == fresh_text

def _three_seat_spaces() -> tuple[ConstraintSpace, ConstraintSpace, ConstraintSpace]:
    entities = ("p0", "p1", "p2")
    counts = {"ally": 2, "rival": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    focal = ConstraintSpace.from_label_counts(
        entities, counts, pinned_labels={"p0": ("ally",)}
    )
    group = ConstraintSpace.from_label_counts(
        entities, counts, pinned_labels={"p1": ("ally",)}
    )
    return public, focal, group

def test_pure_singleton_speech_short_circuits_selector_and_planner() -> None:
    """Pure 1-action speech turns must skip frontier_policy.py and PlannerTurnTrace."""
    public, focal, _ = _three_seat_spaces()
    exploding_frontier = GEN0_GENOME.with_slot(
        "frontier_policy.py",
        "def appraise_frontier(payload):\n    raise RuntimeError('should not run on pure speech')\n",
    )
    agent = CounterArcAgent(
        "p0",
        genome=exploding_frontier,
        client=LLMClient(provider="stub"),
        seat_ids=("p0", "p1", "p2"),
    )
    agent.initialize_epistemics(
        EpistemicSeed(public_space=public, focal_space=focal)
    )
    stage = StageSpec(
        stage_id="discuss_1",
        step=1,
        kind="sequential",
        modality="communication",
        actor_ids=("p0",),
        action_ids=("speak",),
        channel=ChannelSpec(channel_id="discussion", scope="public"),
        stimulus="Discuss publicly.",
    )
    legal = (ActionCandidate(action_id="speak", actor_id="p0", label="Speak"),)
    decision = agent.decide(
        stage,
        legal,
        context=TurnContext(
            step=1,
            participants=("p0", "p1", "p2"),
            speech_draft_override="Let us review the public record.",
        ),
    )
    assert decision.action_id == "speak"
    assert decision.utterance is not None
    tel = agent.telemetry()
    assert tel.speeches == 1
    assert tel.actions == 0
    assert tel.slot_errors == ()
    trace = agent.cognitive_trace()
    assert len(trace.speech_turns) == 1
    assert len(trace.planner_turns) == 0

def test_selector_renders_group_spaces_and_clears_private_plan_on_quantal_resample() -> None:
    """Selector renders active group spaces and clears private_plan when quantal mixing resamples."""
    public, focal, group = _three_seat_spaces()
    spec = GroupSpaceSpec(
        space_id="group:bloc",
        space=group,
        members=frozenset({"p0", "p1"}),
        kind="own",
        role="ally_audience",
    )

    def responder(_prompt: str, _system: str | None) -> str:
        return '{"private_plan": "I strongly pick a0.", "action_id": "a0"}'

    # Try a handful of mix_seeds until quantal resample flips away from "a0".
    flipped = False
    for mix_seed in range(32):
        agent = CounterArcAgent(
            "p0",
            genome=GEN0_GENOME,
            client=LLMClient(provider="stub", stub_responder=responder),
            seat_ids=("p0", "p1", "p2"),
            group_space_mode="all",
            frontier_mix_tau=1.0,
            mix_seed=mix_seed,
        )
        agent.initialize_epistemics(
            EpistemicSeed(
                public_space=public, focal_space=focal, group_spaces=(spec,)
            )
        )
        assert agent.selector is not None
        posterior_text = agent.selector._posterior_text()
        assert "group:bloc" in posterior_text

        stage = StageSpec(
            stage_id="choose",
            step=1,
            kind="sequential",
            modality="action",
            actor_ids=("p0",),
            action_ids=("a0", "a1"),
        )
        legal = (
            ActionCandidate(
                action_id="a0",
                actor_id="p0",
                outcome_branches=(
                    OutcomeBranchSpec(probability=1.0, leaf=PointLeafSpec(value=0.5)),
                ),
            ),
            ActionCandidate(
                action_id="a1",
                actor_id="p0",
                outcome_branches=(
                    OutcomeBranchSpec(probability=1.0, leaf=PointLeafSpec(value=0.5)),
                ),
            ),
        )
        decision = agent.decide(
            stage, legal, context=TurnContext(step=1, participants=("p0", "p1", "p2"))
        )
        trace = agent.cognitive_trace()
        assert len(trace.planner_turns) == 1
        assert trace.planner_turns[0].focal_entropy > 0.0
        assert trace.planner_turns[0].public_entropy > 0.0
        if decision.action_id != "a0":
            assert decision.reasoning == ""
            assert trace.planner_turns[0].private_plan == ""
            flipped = True
            break
    assert flipped, "expected quantal mix to resample away from a0 for at least one seed"

def test_single_allowed_action_skips_action_llm_and_reuses_planning(
    monkeypatch: Any,
) -> None:
    calls = {"llm": 0}

    def responder(prompt: str, system: str | None) -> dict[str, Any]:
        _ = (prompt, system)
        calls["llm"] += 1
        return {"speech": "I follow the public record."}

    env = ToyEnv({"id": 0, "talk": True}, seed=0)
    agent = CounterArcAgent(
        "s0",
        seat_ids=env.participants(),
        client=LLMClient("stub", stub_responder=responder),
    )
    agent.initialize_epistemics(env.epistemic_seed("s0"))
    try:
        stage = env.current_stage()
        assert stage is not None and stage.channel is not None
        legal = env.legal_actions("s0", stage)
        assert agent.selector is not None
        selection = agent.selector.select(
            stage,
            legal,
            TurnContext(step=stage.step, participants=env.participants()),
        )
        assert selection.action_id == "speak"
        assert selection.used_llm is False
        assert calls["llm"] == 0

        assert agent.planner is not None
        original_evaluate = agent.planner.evaluate
        planner_calls = {"count": 0}

        def counted(*args: Any, **kwargs: Any) -> Any:
            planner_calls["count"] += 1
            return original_evaluate(*args, **kwargs)

        monkeypatch.setattr(agent.planner, "evaluate", counted)

        decision = agent.decide(
            stage,
            legal,
            context=TurnContext(step=stage.step, participants=env.participants()),
        )
        assert decision.utterance is not None
        # Pure 1-action speech stages short-circuit the planner completely.
        assert planner_calls["count"] == 0
    finally:
        world = agent.exported_world()
        if world is not None:
            world.close()


def test_leaf_evaluator_receives_per_branch_expected_info_gain() -> None:
    import math

    import numpy as np

    from counterarc.runtime.planner.leaves import (
        leaf_to_dict,
        response_branch_kl_gains,
        subset_threshold_info_gain,
    )

    assert leaf_to_dict(PointLeafSpec(value=0.5), expected_info_gain=0.4)[
        "expected_info_gain"
    ] == pytest.approx(0.4)

    voi_leaf_genome = GEN0_GENOME.with_slot(
        "leaf_evaluator.py",
        "def score_nonterminal_leaf(payload):\n"
        "    return payload['value'] + 2.0 * payload['expected_info_gain']\n",
    )
    uncertain = _make_space(
        entities=("p0", "p1"),
        labels=("evil", "good"),
        rows=[[1, 0], [1, 1]],
        weights=[0.5, 0.5],
    )
    pinned = _make_space(
        entities=("p0", "p1"),
        labels=("evil", "good"),
        rows=[[1, 0]],
        weights=[1.0],
    )

    # 1. Verify response_branch_kl_gains satisfies E[KL(post || prior)] == I(W; R).
    w = np.asarray([0.5, 0.5], dtype=float)
    cols = [np.asarray([0.9, 0.1]), np.asarray([0.1, 0.9])]
    log_cap = math.log(2.0)
    resp_mi, kl_gains = response_branch_kl_gains(w, cols, log_cap)
    assert resp_mi > 0.0
    assert all(g > 0.0 for g in kl_gains)
    assert 0.5 * kl_gains[0] + 0.5 * kl_gains[1] == pytest.approx(resp_mi, abs=1e-12)

    # 2. SubsetThresholdLeafSpec and observation_op branches pass non-zero expected_info_gain.
    runner = SandboxedSlotRunner(
        voi_leaf_genome.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )
    tracker = HeterogeneousBeliefTracker(
        uncertain, uncertain, focal_id="p0", slot_runner=runner, actor_ids=("p0", "p1")
    )
    planner = SpeculativeSignalingPlanner(None, "p0", tracker, runner, voi_weight=0.04)

    subset_spec = SubsetThresholdLeafSpec(
        entities=("p1",),
        target_labels=("evil",),
        threshold_count=1,
        activation_rate=1.0,
        below_threshold_value=1.0,
        above_threshold_value=0.0,
        risk_scale=0.0,
    )
    subset_cand = ActionCandidate(
        action_id="subset_probe",
        actor_id="p0",
        outcome_branches=(
            OutcomeBranchSpec(outcome="mission", probability=1.0, leaf=subset_spec),
        ),
    )
    obs_cand = ActionCandidate(
        action_id="obs_probe",
        actor_id="p0",
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="fold_end",
                probability=0.5,
                terminal=True,
                terminal_utility=0.5,
                leaf=PointLeafSpec(value=0.5, terminal=True),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="fold",
                    legal_actions=("fold", "call"),
                    public_label_likelihoods={"evil": 0.9, "good": 0.1},
                ),
            ),
            OutcomeBranchSpec(
                outcome="continue_call",
                probability=0.5,
                terminal=False,
                leaf=PointLeafSpec(value=0.5),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="call",
                    legal_actions=("fold", "call"),
                    public_label_likelihoods={"evil": 0.1, "good": 0.9},
                ),
            ),
        ),
    )
    res_sub = planner.evaluate((subset_cand,), step=1)
    expected_sub_ig = subset_threshold_info_gain(
        subset_spec, tracker.focal_space, max(math.log(2.0), tracker.initial_log_capacity)
    )
    assert expected_sub_ig > 0.0
    assert res_sub.by_id("subset_probe").continuation_value == pytest.approx(
        0.5 + 2.0 * expected_sub_ig
    )
    assert planner.last_leaf_payloads
    assert all(
        p["expected_info_gain"] == pytest.approx(expected_sub_ig)
        for p in planner.last_leaf_payloads
    )
    # Direct _continuation_stats() call without branch_info_gains still computes branch VoI.
    direct_cont, *_ = planner._continuation_stats(subset_cand)
    assert direct_cont == pytest.approx(0.5 + 2.0 * expected_sub_ig)

    res_obs = planner.evaluate((obs_cand,), step=1)
    assert planner.last_leaf_payloads
    captured_obs_ig = planner.last_leaf_payloads[0]["expected_info_gain"]
    assert captured_obs_ig > 0.0
    assert res_obs.by_id("obs_probe").continuation_value == pytest.approx(
        0.5 * 0.5 + 0.5 * (0.5 + 2.0 * captured_obs_ig)
    )

    # 3. Pinned focal space yields expected_info_gain == 0.0 on leaf payloads.
    pinned_tracker = HeterogeneousBeliefTracker(
        pinned, pinned, focal_id="p0", slot_runner=runner, actor_ids=("p0", "p1")
    )
    pinned_planner = SpeculativeSignalingPlanner(
        None, "p0", pinned_tracker, runner, voi_weight=0.04
    )
    res_pin = pinned_planner.evaluate((obs_cand,), step=1)
    assert res_pin.by_id("obs_probe").expected_info_gain == 0.0
    assert pinned_planner.last_leaf_payloads[0]["expected_info_gain"] == 0.0
    assert res_pin.by_id("obs_probe").continuation_value == pytest.approx(0.5)


def test_frontier_ast_voi_detection_and_handles_voi_override() -> None:
    uncertain = _make_space(
        entities=("p0", "p1"),
        labels=("evil", "good"),
        rows=[[1, 0], [1, 1]],
        weights=[0.5, 0.5],
    )
    probe_cand = ActionCandidate(
        action_id="probe",
        actor_id="p0",
        domain_features={"signal_value": 0.0},
        outcome_branches=(
            OutcomeBranchSpec(
                outcome="fold_end",
                probability=0.5,
                terminal=True,
                terminal_utility=0.5,
                leaf=PointLeafSpec(value=0.5, terminal=True),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="fold",
                    legal_actions=("fold", "call"),
                    public_label_likelihoods={"evil": 0.9, "good": 0.1},
                ),
            ),
            OutcomeBranchSpec(
                outcome="continue",
                probability=0.5,
                terminal=False,
                leaf=PointLeafSpec(value=0.5),
                observation_op=ActionLikelihoodOp(
                    actor_id="p1",
                    action="call",
                    legal_actions=("fold", "call"),
                    public_label_likelihoods={"evil": 0.1, "good": 0.9},
                ),
            ),
        ),
    )

    def _run(frontier_code: str) -> tuple[PlannedAction, float]:
        slots = dict(GEN0_GENOME.slots)
        slots["frontier_policy.py"] = frontier_code
        runner = SandboxedSlotRunner(
            slots,
            expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
        )
        tracker = HeterogeneousBeliefTracker(
            uncertain, uncertain, focal_id="p0", slot_runner=runner, actor_ids=("p0", "p1")
        )
        planner = SpeculativeSignalingPlanner(None, "p0", tracker, runner, voi_weight=0.04)
        plan = planner.evaluate((probe_cand,), step=1).by_id("probe")
        focal_ent = float(tracker.entropies()["focal"])
        return plan, focal_ent

    # 1. Comment & docstring mentioning expected_info_gain MUST NOT disable Core's VoI bonus.
    comment_doc_policy = '''"""Ignore expected_info_gain in docstring."""
def appraise_frontier(payload):
    """Also mention expected_info_gain here."""
    # expected_info_gain in comment
    return {
        "credal_conservatism": 0.5,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": 1.0,
        "protect_top_priority": False,
        "priority_scores": {a["action_id"]: a["total_value"] for a in payload["actions"]},
        "soft_veto_ids": [],
    }
'''
    plan_cd, focal_ent = _run(comment_doc_policy)
    expected_bonus = 0.04 * focal_ent * plan_cd.expected_info_gain
    assert expected_bonus > 0.0
    assert plan_cd.effective_priority == pytest.approx(plan_cd.total_value + expected_bonus)

    # 2. Explicit handles_voi=True disables Core's VoI bonus even without mentioning expected_info_gain.
    explicit_true_policy = """def appraise_frontier(payload):
    return {
        "credal_conservatism": 0.5,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": 1.0,
        "protect_top_priority": False,
        "handles_voi": True,
        "priority_scores": {a["action_id"]: a["total_value"] for a in payload["actions"]},
        "soft_veto_ids": [],
    }
"""
    plan_true, _ = _run(explicit_true_policy)
    assert plan_true.effective_priority == pytest.approx(plan_true.total_value)

    # 3. Explicit handles_voi=True also disables fallback VoI when priority_scores is omitted.
    explicit_true_fallback = """def appraise_frontier(payload):
    return {
        "credal_conservatism": 0.5,
        "handles_voi": True,
    }
"""
    plan_true_fb, _ = _run(explicit_true_fallback)
    assert plan_true_fb.effective_priority == pytest.approx(plan_true_fb.total_value)

    # 4. Explicit handles_voi=False forces Core's VoI bonus ON even when code reads expected_info_gain.
    explicit_false_policy = """def appraise_frontier(payload):
    return {
        "credal_conservatism": 0.5,
        "dominance_epsilon": 0.0,
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": 1.0,
        "protect_top_priority": False,
        "handles_voi": False,
        "priority_scores": {
            a["action_id"]: a["total_value"] + 0.0 * a["expected_info_gain"]
            for a in payload["actions"]
        },
        "soft_veto_ids": [],
    }
"""
    plan_false, _ = _run(explicit_false_policy)
    assert plan_false.effective_priority == pytest.approx(
        plan_false.total_value + expected_bonus
    )
