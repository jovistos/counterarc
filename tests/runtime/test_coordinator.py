from __future__ import annotations

import pytest
from canonarc import World
from canonarc.tom import ConstraintSpace

from counterarc.core.channels import (
    StageSpec,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    EpistemicSeed,
    ObservationEvent,
    OutcomeBranchSpec,
    PartitionCoordinationSpec,
    PointLeafSpec,
    QuotaCoordinationSpec,
)
from counterarc.core.llm import LLMClient
from counterarc.core.ports import TurnContext
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.coordinator import SymmetryCoordinator
from counterarc.runtime.memory import WorldMemoryAdapter
from counterarc.runtime.planner import SpeculativeSignalingPlanner
from counterarc.runtime.schema import GEN0_GENOME
from counterarc.runtime.tom import HeterogeneousBeliefTracker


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

def _group_coordinator(
    seat: str,
    seat_ids: tuple[str, ...],
    *,
    group_members: tuple[str, ...] | None = None,
) -> SymmetryCoordinator:
    memory = WorldMemoryAdapter(seat, seat_ids=seat_ids)
    members = tuple(group_members or seat_ids)
    memory.ingest_event(
        ObservationEvent(
            event_id=f"coordination_group_{seat}",
            step=0,
            scope="group",
            group_members=members,
            summary="Coordination group common knowledge.",
        )
    )
    return SymmetryCoordinator(
        seat,
        timeline=memory.timeline,
        seat_order={member: index for index, member in enumerate(seat_ids)},
    )

def _share_group(
    agents: dict[str, CounterArcAgent],
    group_members: tuple[str, ...],
) -> None:
    event = ObservationEvent(
        event_id="shared_coordination_group",
        step=0,
        scope="group",
        group_members=group_members,
        summary="Coordination group common knowledge.",
    )
    for agent in agents.values():
        agent.observe((event,))

def _branch(value: float) -> tuple[OutcomeBranchSpec, ...]:
    return (
        OutcomeBranchSpec(
            probability=1.0,
            leaf=PointLeafSpec(value=value, confidence=1.0, support=1.0, risk=0.0),
        ),
    )

def _make_agent(
    seat_id: str,
    seat_ids: tuple[str, ...],
    public: ConstraintSpace,
    focal: ConstraintSpace,
) -> CounterArcAgent:
    agent = CounterArcAgent(
        seat_id,
        seat_ids=seat_ids,
        use_llm_for_actions=False,
    )
    agent.initialize_epistemics(
        EpistemicSeed(public_space=public, focal_space=focal)
    )
    return agent

def test_non_pivotal_disrupt_pays_public_exposure_and_floats() -> None:
    world = World(":memory:")
    try:
        planner = SpeculativeSignalingPlanner(
            world.timeline("main"),
            "seat_0",
            _tracker(),
            SandboxedSlotRunner(GEN0_GENOME.slots),
            exposure_weight=1.0,
        )
        disrupt = ActionCandidate(
            action_id="reject",
            actor_id="seat_0",
            signaling_preview=ActionLikelihoodOp(
                actor_id="seat_0",
                action="reject",
                legal_actions=("reject", "approve"),
                public_label_likelihoods={"evil": 0.9, "good": 0.1},
            ),
            outcome_branches=_branch(0.55),
        )
        float_action = ActionCandidate(
            action_id="approve",
            actor_id="seat_0",
            signaling_preview=ActionLikelihoodOp(
                actor_id="seat_0",
                action="approve",
                legal_actions=("reject", "approve"),
                public_label_likelihoods={"evil": 0.5, "good": 0.5},
            ),
            outcome_branches=_branch(0.50),
        )
        planning = planner.evaluate(
            [disrupt, float_action],
            step=1,
            actor_id="seat_0",
            legal_actions=["reject", "approve"],
            history_token="round-1",
        )
        assert {plan.action_id for plan in planning.candidates} == {
            "reject",
            "approve",
        }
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
        # The speculative public trace never leaks into the real timeline.
        assert world.timeline("main").info().head_step == 0
    finally:
        world.close()

def test_coordination_plan_rotates_deterministically_and_ranks_members() -> None:
    coordinator = SymmetryCoordinator(
        "seat_0", seat_order={"seat_0": 0, "seat_1": 1, "seat_2": 2}
    )
    plan = coordinator.plan(history_token="round-1")
    assert plan.group_members == ("seat_0", "seat_1", "seat_2")
    assert plan.ranked_members == ("seat_0", "seat_1", "seat_2")
    assert plan.rank_of("seat_0") == 0
    assert plan.rank_of("seat_2") == 2
    with pytest.raises(KeyError):
        plan.rank_of("outsider")

    rotation = plan.rotation_index % len(plan.ranked_members)
    assert plan.rotated_members() == (
        plan.ranked_members[rotation:] + plan.ranked_members[:rotation]
    )
    assert coordinator.plan(history_token="round-1") == plan

    tokens = (f"round-{index}" for index in range(100))
    rotating_token = next(
        (
            token
            for token in tokens
            if coordinator.plan(history_token=token).rotation_index
            % len(plan.ranked_members)
            != 0
        ),
        None,
    )
    assert rotating_token is not None
    rotated = coordinator.plan(history_token=rotating_token)
    assert rotated.rotated_members()[0] != rotated.ranked_members[0]

def test_quota_coordination_spec_resolves_one_active_and_rest_passive() -> None:
    seat_ids = ("seat_0", "seat_1", "seat_2")
    coordinators = {
        seat: _group_coordinator(seat, seat_ids) for seat in seat_ids
    }
    token = "quota-round-1"
    spec = QuotaCoordinationSpec(
        active_count=1,
        eligible_actors=seat_ids,
        active_action="fail",
        passive_action="pass",
    )
    plan = coordinators["seat_0"].plan(
        group_members=seat_ids, history_token=token
    )
    active = plan.rotated_members()[0]
    assignments = {
        seat: coordinators[seat].resolve_action(
            spec,
            legal_action_ids=("pass", "fail"),
            history_token=token,
        )
        for seat in seat_ids
    }
    assert sum(value == "fail" for value in assignments.values()) == 1
    assert assignments[active] == "fail"
    assert all(
        assignments[seat] == "pass" for seat in seat_ids if seat != active
    )
    # Ineligible actors and illegal assigned actions resolve to None.
    outsider = _group_coordinator(
        "seat_9", ("seat_0", "seat_1", "seat_2", "seat_9")
    )
    assert (
        outsider.resolve_action(
            spec,
            legal_action_ids=("pass", "fail"),
            history_token=token,
        )
        is None
    )
    assert (
        coordinators[active].resolve_action(
            spec,
            legal_action_ids=("pass",),
            history_token=token,
        )
        is None
    )

def test_partition_coordination_spec_resolves_distinct_actions() -> None:
    seat_ids = ("seat_0", "seat_1", "seat_2")
    coordinators = {
        seat: _group_coordinator(seat, seat_ids) for seat in seat_ids
    }
    token = "partition-round-1"
    spec = PartitionCoordinationSpec(
        eligible_actors=seat_ids, ordered_actions=("a", "b", "c")
    )
    plan = coordinators["seat_0"].plan(
        group_members=seat_ids, history_token=token
    )
    order = plan.rotated_members()
    assignments = {
        seat: coordinators[seat].resolve_action(
            spec,
            legal_action_ids=("a", "b", "c"),
            history_token=token,
        )
        for seat in seat_ids
    }
    assert sorted(v for v in assignments.values() if v is not None) == ["a", "b", "c"]
    for index, seat in enumerate(order):
        assert assignments[seat] == ("a", "b", "c")[index % 3]

def test_two_agents_quota_coordinate_to_distinct_actions_despite_dominance() -> None:
    seat_ids = ("seat_0", "seat_1")
    public = ConstraintSpace.from_label_counts(seat_ids, {"good": 1, "evil": 1})
    focal = ConstraintSpace.from_label_counts(
        seat_ids,
        {"good": 1, "evil": 1},
        pinned_labels={"seat_0": ["evil"], "seat_1": ["good"]},
    )
    agents = {
        seat: _make_agent(seat, seat_ids, public, focal) for seat in seat_ids
    }
    _share_group(agents, seat_ids)
    spec = QuotaCoordinationSpec(
        active_count=1,
        eligible_actors=seat_ids,
        active_action="fail",
        passive_action="pass",
    )
    stage = StageSpec(
        stage_id="quest_vote_1",
        step=3,
        kind="simultaneous",
        modality="action",
        actor_ids=seat_ids,
        action_ids=("pass", "fail"),
    )
    context = TurnContext(step=3, participants=seat_ids)
    try:
        decisions = {}
        for seat, agent in agents.items():
            candidates = (
                ActionCandidate(
                    action_id="pass",
                    label="Pass",
                    outcome_branches=_branch(0.1),
                    coordination=spec,
                ),
                ActionCandidate(
                    action_id="fail",
                    label="Fail",
                    outcome_branches=_branch(0.95),
                    coordination=spec,
                ),
            )
            decisions[seat] = agent.decide(
                stage, candidates, context=context
            ).action_id
        assert sorted(v for v in decisions.values() if v is not None) == ["fail", "pass"]
    finally:
        for agent in agents.values():
            world = agent.exported_world()
            if world is not None:
                world.close()

def test_agent_coordination_never_selects_a_catastrophic_candidate() -> None:
    seat_ids = ("seat_0", "seat_1")
    public = ConstraintSpace.from_label_counts(seat_ids, {"good": 1, "evil": 1})
    focal = ConstraintSpace.from_label_counts(
        seat_ids,
        {"good": 1, "evil": 1},
        pinned_labels={"seat_0": ["evil"], "seat_1": ["good"]},
    )
    agent = _make_agent("seat_0", seat_ids, public, focal)
    try:
        _share_group({"seat_0": agent}, seat_ids)
        assert agent.coordinator is not None
        spec = QuotaCoordinationSpec(
            active_count=1,
            eligible_actors=seat_ids,
            active_action="fail",
            passive_action="pass",
        )
        token = agent.coordinator.public_history_token()
        assigned = agent.coordinator.resolve_action(
            spec,
            legal_action_ids=("pass", "fail"),
            history_token=token,
        )
        assert assigned in {"pass", "fail"}
        safe_action = "pass" if assigned == "fail" else "fail"
        candidates = (
            ActionCandidate(
                action_id=assigned,
                label=assigned.title(),
                catastrophic=True,
                outcome_branches=_branch(0.9),
                coordination=spec,
            ),
            ActionCandidate(
                action_id=safe_action,
                label=safe_action.title(),
                catastrophic=False,
                outcome_branches=_branch(0.1),
                coordination=spec,
            ),
        )
        stage = StageSpec(
            stage_id="quest_vote_catastrophic",
            step=3,
            kind="simultaneous",
            modality="action",
            actor_ids=seat_ids,
            action_ids=("pass", "fail"),
        )
        decision = agent.decide(
            stage,
            candidates,
            context=TurnContext(step=3, participants=seat_ids),
        )
        assert decision.action_id == safe_action
        assert decision.action_id != assigned
    finally:
        world = agent.exported_world()
        if world is not None:
            world.close()

def test_action_llm_cannot_override_symmetry_coordinator() -> None:

    seat_ids = ("seat_0", "seat_1")
    public = ConstraintSpace.from_label_counts(seat_ids, {"good": 1, "evil": 1})
    focal = ConstraintSpace.from_label_counts(
        seat_ids,
        {"good": 1, "evil": 1},
        pinned_labels={"seat_0": ["evil"], "seat_1": ["good"]},
    )
    llm_calls = {"count": 0}

    def always_fail(_prompt: str, _system: str | None) -> dict[str, str]:
        llm_calls["count"] += 1
        return {"action_id": "fail"}

    client = LLMClient(provider="stub", stub_responder=always_fail)
    agents: dict[str, CounterArcAgent] = {}
    for seat in seat_ids:
        agent = CounterArcAgent(
            seat,
            seat_ids=seat_ids,
            client=client,
            use_llm_for_actions=True,
        )
        agent.initialize_epistemics(EpistemicSeed(public_space=public, focal_space=focal))
        agents[seat] = agent
    _share_group(agents, seat_ids)
    spec = QuotaCoordinationSpec(
        active_count=1,
        eligible_actors=seat_ids,
        active_action="fail",
        passive_action="pass",
    )
    stage = StageSpec(
        stage_id="quest_vote_llm_override_guard",
        step=3,
        kind="simultaneous",
        modality="action",
        actor_ids=seat_ids,
        action_ids=("pass", "fail"),
    )
    context = TurnContext(step=3, participants=seat_ids)
    try:
        decisions = {}
        for seat, agent in agents.items():
            candidates = (
                ActionCandidate(
                    action_id="pass",
                    label="Pass",
                    outcome_branches=_branch(0.1),
                    coordination=spec,
                ),
                ActionCandidate(
                    action_id="fail",
                    label="Fail",
                    outcome_branches=_branch(0.95),
                    coordination=spec,
                ),
            )
            decisions[seat] = agent.decide(stage, candidates, context=context).action_id
        assert sorted(v for v in decisions.values() if v is not None) == ["fail", "pass"]
        assert llm_calls["count"] == 0
    finally:
        for agent in agents.values():
            world = agent.exported_world()
            if world is not None:
                world.close()

def _coordinator(
    seat: str,
    seats: tuple[str, ...],
    *,
    group: tuple[str, ...],
) -> SymmetryCoordinator:
    memory = WorldMemoryAdapter(seat, seat_ids=seats)
    memory.ingest_event(
        ObservationEvent(
            event_id=f"group_{seat}",
            step=0,
            scope="group",
            group_members=group,
            summary="Coordination group common knowledge.",
        )
    )
    return SymmetryCoordinator(
        seat,
        timeline=memory.timeline,
        seat_order={member: index for index, member in enumerate(seats)},
    )

def test_coordination_secret_requires_group_membership_not_public_team() -> None:
    seats = ("seat_0", "seat_1", "seat_2")
    spec = QuotaCoordinationSpec(
        active_count=1,
        eligible_actors=("seat_0", "seat_1"),
        active_action="fail",
        passive_action="pass",
    )
    public_only = SymmetryCoordinator(
        "seat_0", seat_order={seat: index for index, seat in enumerate(seats)}
    )
    assert public_only.resolve_action(
        spec, legal_action_ids=("fail", "pass")
    ) is None

    # The group contains S0 and S2, but the public team contains S0 and S1.
    # Intersecting the two leaves fewer than two common-knowledge actors.
    disjoint = _coordinator(
        "seat_0", seats, group=("seat_0", "seat_2")
    )
    assert disjoint.active_groups() == (frozenset({"seat_0", "seat_2"}),)
    assert disjoint.resolve_action(
        spec, legal_action_ids=("fail", "pass")
    ) is None

    aligned = _coordinator(
        "seat_0", seats, group=("seat_0", "seat_1")
    )
    assert aligned.resolve_action(
        spec, legal_action_ids=("fail", "pass")
    ) in {"fail", "pass"}
