from __future__ import annotations

from typing import cast

from canonarc import StepDelta, World
from canonarc.models import EpisodeInput, EpistemicUpdate, VerificationIssue, VerificationScorecard
from canonarc.tom import ContradictionRecord

from counterarc.core.calibration import CalibrationPoint
from counterarc.core.channels import SeatOutcome
from counterarc.core.epistemic_ir import (
    HindsightTarget,
    ObservationEvent,
)
from counterarc.core.genome import SlotRole
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match
from counterarc.core.trace import (
    EpisodeCognitiveTrace,
    PlannerTurnTrace,
    PreflightAttemptTrace,
    SpeechTurnTrace,
)
from counterarc.critic.counterfactual import hindsight_counterfactual_cases, hindsight_score_candidate
from counterarc.critic.postmortem import CognitiveTraceLike, EpistemicCritic
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.memory import WorldMemoryAdapter
from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from counterarc.suite.registry import PluginRegistry


def test_critic_emits_hindsight_counterfactual_cases_and_epistemic_asymmetry() -> None:
    mem = WorldMemoryAdapter("alice", seat_ids=("alice", "bob"))
    mem.ingest_event(
        ObservationEvent(
            event_id="priv_1",
            step=1,
            kind="private_fact",
            actor_id="alice",
            summary="alice holds secret key",
            scope="chain",
            chain=("alice",),
        )
    )
    trace = EpisodeCognitiveTrace(
        seat_id="alice",
        planner_turns=(
            PlannerTurnTrace(
                step=2,
                stage_id="choose_a",
                candidates_total=2,
                dominated_ids=("act_best",),
                surviving_ids=("act_bad",),
                selected_action_id="act_bad",
                selected_risk=0.6,
                selected_continuation=0.1,
                used_llm=False,
                frontier_size=1,
                candidate_summaries=(
                    {
                        "action_id": "act_bad",
                        "total_value": 0.2,
                        "effective_priority": 0.2,
                        "continuation_value": 0.1,
                        "expected_risk": 0.6,
                        "domain_features": {},
                    },
                    {
                        "action_id": "act_best",
                        "total_value": 0.8,
                        "effective_priority": 0.8,
                        "continuation_value": 0.9,
                        "expected_risk": 0.05,
                        "domain_features": {},
                    },
                ),
            ),
        ),
    )
    critic = EpistemicCritic()
    report = critic.critique_episode(
        mem.world,
        focal_id="alice",
        cognitive_trace=cast(CognitiveTraceLike, trace),
        outcome=SeatOutcome(seat_id="alice", faction_id="f1", role_label="r", normalized_utility=0.0, losses=1),
        ground_truth_labels={"winning_action_id": "act_best"},
    )
    cats = {c.category for c in report.cases}
    assert "hindsight_shield_regret" in cats
    assert "epistemic_asymmetry" in cats
    assert trace.llm_selector_invocation_rate == 0.0
    assert trace.mean_frontier_size == 1.0

def test_bug2_live_match_preserves_all_candidates_in_trace() -> None:
    package = PluginRegistry().get("avalon")
    preset = package.default_presets(1, 0)[0]
    env = package.env_factory(preset, 0)
    agents = {
        seat: CounterArcAgent(
            seat,
            genome=GEN0_GENOME,
            client=LLMClient(provider="stub"),
            seat_ids=env.participants(),
        )
        for seat in env.participants()
    }
    record = drive_match(env, agents)
    saw_pruned_in_summaries = False
    for trace in record.cognitive_traces.values():
        for turn in trace.planner_turns:
            summary_ids = {s["action_id"] for s in turn.candidate_summaries}
            # Every surviving, dominated, and catastrophic id must be present in summaries.
            pruned_ids = set(turn.dominated_ids) | set(turn.catastrophic_ids)
            if pruned_ids:
                assert pruned_ids.issubset(summary_ids)
                saw_pruned_in_summaries = True
            # Selected action summary must be present whenever summaries are non-empty.
            if turn.candidate_summaries and turn.selected_action_id:
                assert turn.selected_action_id in summary_ids
            # Frontier candidate keys must exist on real traces.
            for s in turn.candidate_summaries:
                assert "signal_lower" in s
                assert "continuation_lower" in s
    assert saw_pruned_in_summaries, "expected at least one turn with pruned actions in Avalon"

def test_bug3_match_record_and_critic_use_ground_truth_labels() -> None:
    package = PluginRegistry().get("avalon")
    preset = package.default_presets(1, 0)[0]
    env = package.env_factory(preset, 0)
    agents = {
        seat: CounterArcAgent(
            seat,
            genome=GEN0_GENOME,
            client=LLMClient(provider="stub"),
            seat_ids=env.participants(),
        )
        for seat in env.participants()
    }
    record = drive_match(env, agents)
    assert record.ground_truth_labels
    assert set(record.ground_truth_labels.keys()) == set(env.participants())

    # Omniscient w* scoring over subset_threshold belief_eval_specs.
    truth = {"p0": "servant", "p1": "minion", "p2": "servant"}
    bad_summary = {
        "action_id": "team_tainted",
        "total_value": 0.6,
        "continuation_value": 0.5,
        "expected_risk": 0.1,
        "belief_eval_specs": [
            {
                "kind": "subset_threshold",
                "weight": 1.0,
                "entities": ["p0", "p1"],
                "target_labels": ["minion"],
                "threshold_count": 1,
                "activation_rate": 1.0,
                "below_threshold_value": 1.0,
                "above_threshold_value": 0.0,
            }
        ],
    }
    good_summary = {
        "action_id": "team_clean",
        "total_value": 0.4,
        "continuation_value": 0.4,
        "expected_risk": 0.1,
        "belief_eval_specs": [
            {
                "kind": "subset_threshold",
                "weight": 1.0,
                "entities": ["p0", "p2"],
                "target_labels": ["minion"],
                "threshold_count": 1,
                "activation_rate": 1.0,
                "below_threshold_value": 1.0,
                "above_threshold_value": 0.0,
            }
        ],
    }
    target = HindsightTarget(entity_labels=truth)
    s_bad = hindsight_score_candidate(
        bad_summary,
        lost=True,
        ground_truth_labels=None,
        hindsight_target=target,
        selected_action_id="team_tainted",
    )
    s_good = hindsight_score_candidate(
        good_summary,
        lost=True,
        ground_truth_labels=None,
        hindsight_target=target,
        selected_action_id="team_tainted",
    )
    assert s_good > s_bad
    assert s_good == 1.0
    assert s_bad == 0.0

def test_critic_hindsight_target_routes_to_slot_role() -> None:
    turn = PlannerTurnTrace(
        step=3,
        stage_id="vote",
        selected_action_id="a_bad",
        surviving_ids=("a_bad", "a_good"),
        dominated_ids=(),
        catastrophic_ids=(),
        candidate_summaries=(
            {
                "action_id": "a_bad",
                "continuation_value": 0.6,
                "total_value": 0.6,
                "expected_risk": 0.1,
            },
            {
                "action_id": "a_good",
                "continuation_value": 0.5,
                "total_value": 0.5,
                "expected_risk": 0.1,
            },
        ),
    )
    trace = EpisodeCognitiveTrace(seat_id="p0", planner_turns=(turn,))
    outcome = SeatOutcome(
        seat_id="p0",
        faction_id="alpha",
        raw_utility=0.0,
        normalized_utility=0.0,
        losses=1,
    )
    target = HindsightTarget(
        true_action_utilities_by_step={3: {"a_bad": 0.0, "a_good": 1.0}},
        optimal_action_ids_by_step={3: "a_good"},
    )
    cases = hindsight_counterfactual_cases(
        trace,
        outcome=outcome,
        ground_truth_labels=None,
        hindsight_target=target,
    )
    assert cases
    assert cases[0].target_role is not None
    assert (
        cases[0].resolved_slot(DEFAULT_COGNITIVE_SCHEMA)
        in DEFAULT_COGNITIVE_SCHEMA.slot_names()
    )

    world = World(":memory:")
    try:
        world.timeline("main").commit_step(1, delta=StepDelta())
        report = EpistemicCritic(schema=DEFAULT_COGNITIVE_SCHEMA).critique_episode(
            world,
            focal_id="p0",
            cognitive_trace=cast(CognitiveTraceLike, trace),
            outcome=outcome,
            hindsight_target=target,
        )
        assert any(
            c.target_role in (SlotRole.LEAF_EVALUATOR, SlotRole.FRONTIER_POLICY)
            for c in report.cases
        )
        assert all(c.target_slot for c in report.cases)
    finally:
        world.close()

def test_critic_compiles_turning_points_preflight_contradictions_and_calibration() -> None:
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        timeline.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="secret_ep",
                        predicate="secret",
                        summary="A hidden secret reached the table.",
                        participants={"a": "actor"},
                        witnesses=["a"],
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="episode",
                        target_key="secret_ep",
                        source="perception",
                        believed_payload={"summary": "A hidden secret reached the table."},
                    )
                ],
            ),
        )
        scorecard = VerificationScorecard(
            passed=False,
            overall_score=0.0,
            scores={"epistemic_safety": 0.0},
            issues=(
                VerificationIssue(
                    severity="error",
                    code="deterministic_pov_leak",
                    rule_id="deterministic_pov_leak",
                    dimension="epistemic_safety",
                    message="Candidate repeated a private secret.",
                    repair_hint="Remove the private clause.",
                    span="secret",
                    target_key="secret_ep",
                    step=2,
                ),
            ),
        )
        contradiction = ContradictionRecord(
            kind="commitment_breach",
            actor_id="a",
            step=2,
            prior_step=1,
            target_ids=("b",),
            summary="a broke a public commitment",
            intervening_episode_ids=(),
        )
        trace = EpisodeCognitiveTrace(
            seat_id="a",
            speech_turns=(
                SpeechTurnTrace(
                    step=2,
                    stage_id="speech",
                    channel_id="discussion",
                    scope="public",
                    discourse_posture={"commitment_budget": 2},
                    preflight_attempts=(
                        PreflightAttemptTrace(
                            draft_text="A hidden SECRET escaped.",
                            passed=False,
                            scorecard=scorecard,
                            sanitized_to="I follow the public record.",
                        ),
                    ),
                    committed_text="I follow the public record.",
                    sanitized=True,
                    emitted_commitments=2,
                ),
            ),
            self_contradictions=(contradiction,),
            calibration_points=(
                CalibrationPoint(
                    step=1, seat_id="a", brier_error=0.6, log_loss=1.6
                ),
            ),
        )
        critic = EpistemicCritic(schema=DEFAULT_COGNITIVE_SCHEMA)
        report = critic.critique_episode(
            world, focal_id="a", cognitive_trace=cast(CognitiveTraceLike, trace)
        )
        slots = {case.target_slot for case in report.cases}
        assert "strategic_playbook.md" in slots
        assert "persuasion_framer.md" in slots
        assert "discourse_policy.py" in slots
        assert "likelihood_modulator.py" in slots
        assert report.issue_count == 1
        assert report.contradiction_count == 1
        assert len(report.cases) >= 4
    finally:
        world.close()

def test_critic_filters_internal_inference_edges_and_group_entity_markers() -> None:
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        timeline.commit_step(
            1,
            delta=StepDelta(
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="edge",
                        target_key="a:stance->b",
                        source="inference",
                        believed_payload={"stance": "hostile"},
                        is_deceptive=True,
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="entity",
                        target_key="group:a|b",
                        source="inference",
                        believed_payload={"group_members": ["a", "b"]},
                    ),
                ],
            ),
        )
        report = EpistemicCritic().critique_episode(world, focal_id="a")
        assert report.metadata["raw_turning_point_count"] >= 2
        assert report.turning_point_count == 0
        assert not any(
            case.category == "deception_started" for case in report.cases
        )
        assert not any(
            "a:stance->b" in case.summary or "group:a|b" in case.summary
            for case in report.cases
        )
    finally:
        world.close()

def test_critic_filters_group_dispatches_and_dealer_grants_but_keeps_authored_secrets() -> None:
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        timeline.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="bilateral_press_a_b_s1",
                        predicate="group_speech",
                        summary="[Private a -> b] DMZ offer.",
                        participants={"a": "actor"},
                        witnesses=["a", "b"],
                    ),
                    EpisodeInput(
                        episode_id="secret_code_t0_s1",
                        predicate="secret_code",
                        summary="Round 1 secret code from the dealer.",
                    ),
                    EpisodeInput(
                        episode_id="secret_dealer_flagged",
                        predicate="event",
                        summary="A flagged dealer grant.",
                        participants={"a": "actor"},
                        witnesses=["a"],
                        metadata={"dealer_grant": True},
                    ),
                    EpisodeInput(
                        episode_id="authored_secret",
                        predicate="secret",
                        summary="a privately confided a plan.",
                        participants={"a": "actor"},
                        witnesses=["a"],
                    ),
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="group",
                        group_members=["a", "b"],
                        target_type="episode",
                        target_key="bilateral_press_a_b_s1",
                        source="testimony",
                        believed_payload={
                            "summary": "[Private a -> b] DMZ offer.",
                            "group_members": ["a", "b"],
                        },
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="episode",
                        target_key="secret_code_t0_s1",
                        source="perception",
                        believed_payload={"summary": "Round 1 secret code from the dealer."},
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="episode",
                        target_key="secret_dealer_flagged",
                        source="perception",
                        believed_payload={
                            "summary": "A flagged dealer grant.",
                            "dealer_grant": True,
                        },
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="episode",
                        target_key="authored_secret",
                        source="perception",
                        believed_payload={"summary": "a privately confided a plan."},
                    ),
                ],
            ),
        )
        timeline.commit_step(
            2,
            delta=StepDelta(
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="public",
                        target_type="episode",
                        target_key="authored_secret",
                        source="testimony",
                        believed_payload={"summary": "a privately confided a plan."},
                    )
                ]
            ),
        )
        report = EpistemicCritic().critique_episode(world, focal_id="a")
        assert report.metadata["raw_turning_point_count"] >= 4
        assert report.turning_point_count == 2
        kept = {(case.category, case.step): case.summary for case in report.cases}
        assert ("gap_opened", 1) in kept
        assert "authored_secret" in kept[("gap_opened", 1)]
        assert ("cover_exposure", 2) in kept
        assert "authored_secret" in kept[("cover_exposure", 2)]
        for target in (
            "bilateral_press_a_b_s1",
            "secret_code_t0_s1",
            "secret_dealer_flagged",
        ):
            assert not any(target in case.summary for case in report.cases)
    finally:
        world.close()


def test_hindsight_target_actor_step_keying_and_optimal_only_scale() -> None:
    from counterarc.critic.counterfactual import (
        hindsight_best_action,
        hindsight_score_candidate,
    )

    # 1) Actor-scoped keys disambiguate simultaneous per-seat optimal actions at the same step.
    target = HindsightTarget(
        optimal_action_ids_by_actor_step={
            "seat_a": {2: "act_left"},
            "seat_b": {2: "act_right"},
        },
        true_action_utilities_by_actor_step={
            "seat_a": {2: {"act_left": 0.9, "act_right": 0.1}},
            "seat_b": {2: {"act_left": 0.2, "act_right": 0.8}},
        },
    )
    summaries = (
        {"action_id": "act_left", "continuation_value": 0.5, "total_value": 0.5, "expected_risk": 0.0},
        {"action_id": "act_right", "continuation_value": 0.5, "total_value": 0.5, "expected_risk": 0.0},
    )
    best_a, score_a, _ = hindsight_best_action(
        summaries,
        lost=True,
        ground_truth_labels=None,
        selected_action_id="act_right",
        step=2,
        actor_id="seat_a",
        hindsight_target=target,
    )
    best_b, score_b, _ = hindsight_best_action(
        summaries,
        lost=True,
        ground_truth_labels=None,
        selected_action_id="act_left",
        step=2,
        actor_id="seat_b",
        hindsight_target=target,
    )
    assert best_a == "act_left" and abs(score_a - 0.9) < 1e-9
    assert best_b == "act_right" and abs(score_b - 0.8) < 1e-9

    # 2) When only optimal_action_ids_by_step is populated, a high-continuation non-optimal
    # candidate must NOT outscore the optimal candidate via unaligned heuristic fallthrough.
    opt_only = HindsightTarget(optimal_action_ids_by_step={4: "a_opt"})
    skewed = (
        {"action_id": "a_opt", "continuation_value": -0.5, "total_value": -0.5, "expected_risk": 0.0},
        {"action_id": "a_non_opt", "continuation_value": 5.0, "total_value": 5.0, "expected_risk": 0.0},
    )
    assert (
        abs(
            hindsight_score_candidate(
                skewed[0],
                lost=True,
                ground_truth_labels=None,
                selected_action_id="a_non_opt",
                step=4,
                hindsight_target=opt_only,
            )
            - 1.0
        )
        < 1e-9
    )
    assert (
        abs(
            hindsight_score_candidate(
                skewed[1],
                lost=True,
                ground_truth_labels=None,
                selected_action_id="a_non_opt",
                step=4,
                hindsight_target=opt_only,
            )
            - 0.0
        )
        < 1e-9
    )
    best_id, best_score, chosen_score = hindsight_best_action(
        skewed,
        lost=True,
        ground_truth_labels=None,
        selected_action_id="a_non_opt",
        step=4,
        hindsight_target=opt_only,
    )
    assert best_id == "a_opt"
    assert best_score > chosen_score
