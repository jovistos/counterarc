from __future__ import annotations

import pytest
from canonarc import POVSpec, World
from canonarc.engine.config import RetrievalQuery
from canonarc.models import (
    CommitmentRecord,
    EntityRecord,
    EpisodeInput,
    EpistemicUpdate,
    StepDelta,
)
from canonarc.tom import ConstraintSpace

from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.core.types import ActionCandidate
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.belief_tracker import HeterogeneousBeliefTracker
from counterarc.runtime.coordinator import CommonKnowledgeCoordinator
from counterarc.runtime.genome import GEN0_GENOME
from counterarc.runtime.speculative_planner import SpeculativeSignalingPlanner


def _tracker() -> HeterogeneousBeliefTracker:
    entities = ("seat_0", "seat_1", "seat_2")
    public = ConstraintSpace.from_label_counts(entities, {"good": 2, "evil": 1})
    focal = ConstraintSpace.from_label_counts(
        entities,
        {"good": 2, "evil": 1},
        pinned_labels={"seat_0": ["evil"]},
    )
    return HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="seat_0",
        slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots),
    )


def _planner(world: World) -> SpeculativeSignalingPlanner:
    return SpeculativeSignalingPlanner(
        world.timeline("main"),
        "seat_0",
        _tracker(),
        SandboxedSlotRunner(GEN0_GENOME.slots),
        exposure_weight=1.0,
    )


def _branch(value: float) -> tuple[dict[str, object], ...]:
    return (
        {
            "probability": 1.0,
            "leaf": {"value": value, "confidence": 1.0, "support": 1.0, "risk": 0.0},
        },
    )


def test_non_pivotal_disrupt_pays_full_public_exposure_and_floats() -> None:
    world = World(":memory:")
    try:
        planner = _planner(world)
        disrupt = ActionCandidate(
            action_id="reject",
            actor_id="seat_0",
            public_observation={
                "summary": "seat_0 rejects the public proposal",
                "public_label_likelihoods": {"evil": 0.9, "good": 0.1},
            },
            outcome_branches=_branch(0.55),
        )
        float_action = ActionCandidate(
            action_id="approve",
            actor_id="seat_0",
            public_observation={
                "summary": "seat_0 approves the public proposal",
                "public_label_likelihoods": {"evil": 0.5, "good": 0.5},
            },
            outcome_branches=_branch(0.50),
        )
        planning = planner.evaluate(
            [disrupt, float_action],
            step=1,
            actor_id="seat_0",
            legal_actions=["reject", "approve"],
            history_token="round-1",
        )
        assert {plan.action_id for plan in planning.candidates} == {"reject", "approve"}
        reject_plan = planning.by_id("reject")
        approve_plan = planning.by_id("approve")
        assert reject_plan.public_exposure > 0.0
        assert approve_plan.public_exposure == pytest.approx(0.0)
        assert reject_plan.unconditional_signal == pytest.approx(
            -1.0 * reject_plan.public_exposure
        )
        assert approve_plan.unconditional_signal == pytest.approx(0.0)
        assert reject_plan.continuation_value == pytest.approx(0.55)
        assert approve_plan.continuation_value == pytest.approx(0.50)
        best = max(planning.candidates, key=lambda plan: plan.total_value)
        assert best.action_id == "approve"
        # The speculative public trace must never leak into the real timeline.
        assert world.timeline("main").info().head_step == 0
    finally:
        world.close()


def test_terminal_surrender_is_strictly_dominated_and_terminal_branch_scores_zero() -> None:
    world = World(":memory:")
    try:
        planner = _planner(world)
        identical_public = {
            "summary": "a public move",
            "public_label_likelihoods": {"evil": 0.5, "good": 0.5},
        }
        surrender = ActionCandidate(
            action_id="surrender",
            actor_id="seat_0",
            terminal=True,
            public_observation=identical_public,
        )
        fight = ActionCandidate(
            action_id="fight",
            actor_id="seat_0",
            public_observation=identical_public,
            outcome_branches=_branch(1.0),
        )
        planning = planner.evaluate(
            [surrender, fight],
            step=1,
            actor_id="seat_0",
            legal_actions=["surrender", "fight"],
        )
        assert "surrender" in planning.pruned_action_ids
        assert "surrender" not in {plan.action_id for plan in planning.candidates}
        assert "fight" in {plan.action_id for plan in planning.candidates}
        assert planning.by_id("fight").total_value == pytest.approx(1.0)

        gamble = ActionCandidate(
            action_id="gamble",
            actor_id="seat_0",
            outcome_branches=(
                {"probability": 0.5, "terminal": True, "leaf": {"value": 100.0}},
                {"probability": 0.5, "terminal": False, "leaf": {"value": 1.0}},
            ),
        )
        single = planner.evaluate(
            [gamble],
            step=1,
            actor_id="seat_0",
            legal_actions=["gamble", "other"],
        )
        assert single.by_id("gamble").continuation_value == pytest.approx(0.5)
    finally:
        world.close()


def test_commitment_breach_is_priced_and_an_intervening_episode_excuses_it() -> None:
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        for entity_id in ("seat_0", "target"):
            timeline.entities.register(
                EntityRecord(entity_id=entity_id, canonical_name=entity_id, kind="character"),
                step=0,
            )
        commitment = CommitmentRecord(
            commitment_id="c1",
            actor_id="seat_0",
            predicate="support",
            polarity="affirm",
            target_ids=("target",),
            step=1,
        )
        timeline.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_commit",
                        predicate="commitment",
                        summary="seat_0 commits to support target",
                        participants={"seat_0": "actor", "target": "target"},
                        witnesses=["seat_0"],
                        metadata={"commitments": [commitment.model_dump()]},
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["seat_0"],
                        target_type="episode",
                        target_key="ep_commit",
                        believed_payload={"summary": "seat_0 commits to support target"},
                    )
                ],
            ),
        )
        planner = SpeculativeSignalingPlanner(
            timeline,
            "seat_0",
            _tracker(),
            SandboxedSlotRunner(GEN0_GENOME.slots),
            exposure_weight=1.0,
            commitment_breach_penalty=0.25,
        )
        constant_public = {
            "public_label_likelihoods": {"evil": 0.5, "good": 0.5},
        }
        breach = ActionCandidate(
            action_id="oppose",
            actor_id="seat_0",
            public_observation=constant_public,
            outcome_branches=_branch(0.5),
            metadata={
                "commitment_effects": [
                    {
                        "predicate": "support",
                        "polarity": "deny",
                        "target_ids": ["target"],
                    }
                ]
            },
        )
        keep = ActionCandidate(
            action_id="keep",
            actor_id="seat_0",
            public_observation=constant_public,
            outcome_branches=_branch(0.1),
        )
        planning = planner.evaluate(
            [breach, keep],
            step=2,
            actor_id="seat_0",
            legal_actions=["oppose", "keep"],
        )
        assert planning.by_id("oppose").commitment_breach_ids == ("c1",)
        assert planning.by_id("oppose").public_exposure == pytest.approx(0.25)
        assert planning.by_id("keep").public_exposure == pytest.approx(0.0)

        timeline.commit_step(
            2,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_excuse",
                        predicate="event",
                        summary="seat_0 and target discussed a change of plan",
                        participants={"seat_0": "actor", "target": "target"},
                        witnesses=["seat_0"],
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["seat_0"],
                        target_type="episode",
                        target_key="ep_excuse",
                        believed_payload={"summary": "seat_0 and target discussed a change of plan"},
                    )
                ],
            ),
        )
        excused = planner.evaluate(
            [breach, keep],
            step=3,
            actor_id="seat_0",
            legal_actions=["oppose", "keep"],
        )
        assert excused.by_id("oppose").commitment_breach_ids == ()
        assert excused.by_id("oppose").public_exposure == pytest.approx(0.0)
    finally:
        world.close()


def test_group_members_split_floater_disruptor_without_double_sabotage() -> None:
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        timeline.commit_step(
            1,
            delta=StepDelta(
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="group",
                        group_members=["seat_0", "seat_1"],
                        target_type="entity",
                        target_key="group:seat_0|seat_1",
                        believed_payload={"group_members": ["seat_0", "seat_1"]},
                    )
                ]
            ),
        )
        coordinator = CommonKnowledgeCoordinator(
            timeline,
            "seat_0",
            seat_order={"seat_0": 0, "seat_1": 1},
        )
        groups = coordinator.active_groups()
        assert frozenset({"seat_0", "seat_1"}) in groups
        plan = coordinator.plan(history_token="public-round-1")
        assert set(plan.group_members) == {"seat_0", "seat_1"}
        assert len(plan.floater_ids) == 1
        assert plan.disruptor_id in plan.group_members
        assert plan.primary_actor_id != plan.disruptor_id
        roles = plan.roles()
        assert set(roles.values()) == {"active_disruptor", "designated_primary_actor"}
        assignments = coordinator.sabotage_assignments(
            required_failures=1,
            on_team=["seat_0", "seat_1"],
            history_token="public-round-1",
        )
        assert list(assignments.values()).count("fail") == 1
        assert assignments[plan.disruptor_id] == "fail"
        other = next(member for member in plan.group_members if member != plan.disruptor_id)
        assert assignments[other] == "pass"

        # A blind teammate outside the group cannot join the group plan.
        blind = CommonKnowledgeCoordinator(
            timeline,
            "seat_2",
            seat_order={"seat_0": 0, "seat_1": 1, "seat_2": 2},
        )
        assert blind.active_groups() == ()
        assert blind.plan(history_token="public-round-1").group_members == ("seat_2",)
    finally:
        world.close()


def test_agent_public_speech_goes_through_steprunner_and_commits_cleanly() -> None:
    agent = CounterArcAgent(
        "seat_0",
        seat_ids=("seat_1", "seat_2"),
        best_of_n=2,
    )
    try:
        outcome = agent.generate_public_speech(
            1,
            candidates=[
                "I will follow the public record.",
                "The public record should decide this turn.",
            ],
        )
        assert outcome.commit is not None
        assert outcome.scorecard is not None
        assert outcome.scorecard.passed
        assert outcome.text
        context = agent.timeline.retrieve_context(
            2,
            RetrievalQuery(
                pov=POVSpec.public(),
                top_k_episodes=8,
                top_k_voice=0,
                fallback_on_empty_mentions="all",
                skip_semantic_scoring=True,
                inclusive=True,
            ),
        )
        assert any(episode.episode_id.startswith("ep_speech_") for episode in context.episodes)
    finally:
        agent.world.close()


def test_two_teammate_agents_prevent_double_sabotage_even_after_speech_and_dominance() -> None:
    from counterarc.core.types import ObservationEvent, StageSpec

    seat_ids = ("seat_0", "seat_1", "seat_2")
    agent_a = CounterArcAgent(
        "seat_0",
        seat_ids=seat_ids,
        public_space=ConstraintSpace.from_label_counts(seat_ids, {"good": 1, "evil": 2}),
        focal_space=ConstraintSpace.from_label_counts(
            seat_ids, {"good": 1, "evil": 2}, pinned_labels={"seat_0": ["evil"], "seat_1": ["evil"]}
        ),
    )
    agent_b = CounterArcAgent(
        "seat_1",
        seat_ids=seat_ids,
        public_space=ConstraintSpace.from_label_counts(seat_ids, {"good": 1, "evil": 2}),
        focal_space=ConstraintSpace.from_label_counts(
            seat_ids, {"good": 1, "evil": 2}, pinned_labels={"seat_0": ["evil"], "seat_1": ["evil"]}
        ),
    )
    try:
        group_event = ObservationEvent(
            event_id="init_evil_group",
            step=0,
            kind="role_reveal",
            summary="seat_0 and seat_1 share group membership.",
            scope="group",
            group_members=("seat_0", "seat_1"),
            payload={"faction": "evil"},
        )
        public_event = ObservationEvent(
            event_id="public_round_1",
            step=1,
            kind="proposal",
            actor_id="seat_0",
            summary="seat_0 proposed team [seat_0, seat_1].",
            scope="public",
        )
        for ag in (agent_a, agent_b):
            ag.observe([group_event, public_event])
        # Only seat_0 speaks locally via StepRunner, creating an `ep_speech_*` episode
        # on seat_0's timeline that seat_1 never receives under that episode_id.
        outcome = agent_a.generate_public_speech(
            2, candidates=["The public record supports this team."]
        )
        speech_broadcast = ObservationEvent(
            event_id="speech_step_2",
            step=2,
            kind="discussion",
            actor_id="seat_0",
            summary=outcome.text,
            scope="public",
        )
        for ag in (agent_a, agent_b):
            ag.observe([speech_broadcast])

        assert agent_a.coordinator is not None and agent_b.coordinator is not None
        assert (
            agent_a.coordinator.public_history_token()
            == agent_b.coordinator.public_history_token()
        )

        # Make "fail" strictly dominate "pass" individually so Core's Pareto dominance prunes "pass",
        # verifying that simultaneous group coordination still assigns exactly 1 fail + 1 pass.
        coord_meta = {
            "coordination": {
                "required_failures": 1,
                "on_team": ["seat_0", "seat_1"],
                "fail_action": "fail",
                "pass_action": "pass",
            }
        }
        quest_actions = [
            ActionCandidate(
                action_id="pass",
                label="Pass",
                outcome_branches=_branch(0.1),
                metadata=coord_meta,
            ),
            ActionCandidate(
                action_id="fail",
                label="Fail",
                outcome_branches=_branch(0.95),
                metadata=coord_meta,
            ),
        ]
        stage = StageSpec(
            stage_id="quest_vote_1",
            kind="simultaneous",
            actor_ids=("seat_0", "seat_1"),
            action_ids=("pass", "fail"),
        )
        choice_a = agent_a.select_action(stage, quest_actions, context={"step": 3})
        choice_b = agent_b.select_action(stage, quest_actions, context={"step": 3})
        assert sorted([choice_a, choice_b]) == ["fail", "pass"]
    finally:
        agent_a.world.close()
        agent_b.world.close()



def test_group_coordination_never_selects_a_catastrophic_candidate() -> None:
    from counterarc.core.types import ObservationEvent, StageSpec

    seat_ids = ("seat_0", "seat_1")
    agent = CounterArcAgent(
        "seat_0",
        seat_ids=seat_ids,
        public_space=ConstraintSpace.from_label_counts(
            seat_ids, {"good": 1, "evil": 1}
        ),
        focal_space=ConstraintSpace.from_label_counts(
            seat_ids,
            {"good": 1, "evil": 1},
            pinned_labels={"seat_0": ["evil"], "seat_1": ["good"]},
        ),
    )
    try:
        agent.observe(
            [
                ObservationEvent(
                    event_id="init_evil_group",
                    step=0,
                    kind="role_reveal",
                    summary="seat_0 and seat_1 share group membership.",
                    scope="group",
                    group_members=seat_ids,
                    payload={"faction": "evil"},
                )
            ]
        )
        assert agent.coordinator is not None
        history_token = agent.coordinator.public_history_token()
        assignments = agent.coordinator.sabotage_assignments(
            required_failures=1,
            group_members=seat_ids,
            on_team=seat_ids,
            history_token=history_token,
        )
        assigned = assignments["seat_0"]
        safe_action = "pass" if assigned == "fail" else "fail"
        coordination_meta = {
            "coordination": {
                "required_failures": 1,
                "on_team": list(seat_ids),
                "fail_action": "fail",
                "pass_action": "pass",
            }
        }

        def _candidate(action_id: str, *, catastrophic: bool, value: float) -> ActionCandidate:
            return ActionCandidate(
                action_id=action_id,
                label=action_id.title(),
                catastrophic=catastrophic,
                outcome_branches=(
                    {
                        "probability": 1.0,
                        "leaf": {
                            "value": value,
                            "confidence": 1.0,
                            "support": 1.0,
                            "risk": 0.0,
                        },
                    },
                ),
                metadata=coordination_meta,
            )

        # The coordinator assigns `assigned` to this seat; mark exactly that
        # action catastrophic and verify the selector routes around it.
        candidates = [
            _candidate(assigned, catastrophic=True, value=0.9),
            _candidate(safe_action, catastrophic=False, value=0.1),
        ]
        stage = StageSpec(
            stage_id="quest_vote_catastrophic",
            kind="simultaneous",
            actor_ids=seat_ids,
            action_ids=("pass", "fail"),
        )
        choice = agent.select_action(stage, candidates, context={"step": 3})
        assert choice == safe_action
        assert choice != assigned
    finally:
        agent.world.close()
