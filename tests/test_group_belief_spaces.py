"""Tests for auxiliary group belief spaces and their visibility rules."""

from __future__ import annotations

import pytest
from canonarc import World
from canonarc.tom import ConstraintSpace

from counterarc.core.epistemic_ir import (
    ActionCandidate,
    GroupSpaceSpec,
    normalize_group_space_mode,
)
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.runtime.belief_tracker import (
    ActionObservation,
    HeterogeneousBeliefTracker,
)
from counterarc.runtime.genome import GEN0_GENOME
from counterarc.runtime.persuasion import CrediblePersuasionFramer, GoalOption
from counterarc.runtime.planner import SpeculativeSignalingPlanner

_ENTITIES = ("p0", "p1", "p2")
_COUNTS = {"ally": 2, "rival": 1}


def _spaces() -> tuple[ConstraintSpace, ConstraintSpace, ConstraintSpace, ConstraintSpace]:
    public = ConstraintSpace.from_label_counts(_ENTITIES, _COUNTS)
    focal = ConstraintSpace.from_label_counts(
        _ENTITIES, _COUNTS, pinned_labels={"p0": ["ally"]}
    )
    group = ConstraintSpace.from_label_counts(
        _ENTITIES,
        _COUNTS,
        pinned_labels={"p1": ["ally"]},
    )
    projected = ConstraintSpace.from_label_counts(
        _ENTITIES, _COUNTS, pinned_labels={"p1": ["rival"]}
    )
    return public, focal, group, projected


def _spec(
    space: ConstraintSpace,
    *,
    space_id: str = "group:bloc",
    kind: str = "own",
    role: str = "ally_audience",
    members: frozenset[str] = frozenset({"p0", "p1"}),
) -> GroupSpaceSpec:
    return GroupSpaceSpec(
        space_id=space_id,
        space=space,
        members=members,
        kind=kind,
        role=role,
    )


def test_group_space_modes_gate_registration() -> None:
    public, focal, group, projected = _spaces()
    own_spec = _spec(group)
    projected_spec = _spec(
        projected,
        space_id="projected:rival",
        kind="projected",
        role="adversary_observer",
        members=frozenset({"p1"}),
    )

    def build(mode: str) -> HeterogeneousBeliefTracker:
        return HeterogeneousBeliefTracker(
            public,
            focal,
            focal_id="p0",
            slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots),
            group_spaces=(own_spec, projected_spec),
            group_space_mode=mode,
        )

    off = build("off")
    assert off.group_spaces == {}
    assert set(off.entropies()) == {"public", "focal"}

    own = build("own")
    assert set(own.group_spaces) == {"group:bloc"}
    assert "projected:rival" not in own.group_spaces

    all_spaces = build("all")
    assert set(all_spaces.group_spaces) == {"group:bloc", "projected:rival"}
    assert set(all_spaces.entropies()) == {
        "public",
        "focal",
        "group:bloc",
        "projected:rival",
    }

    # Equal-to-public spaces are dropped unless explicitly kept.
    dropped = HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="p0",
        slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots),
        group_spaces=(_spec(public.copy(), space_id="group:copy"),),
        group_space_mode="all",
    )
    assert dropped.group_spaces == {}
    kept = HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="p0",
        slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots),
        group_spaces=(
            GroupSpaceSpec(
                space_id="group:copy",
                space=public.copy(),
                members=frozenset({"p0", "p1"}),
                keep_when_equal=True,
            ),
        ),
        group_space_mode="all",
    )
    assert "group:copy" in kept.group_spaces

    assert normalize_group_space_mode(False) == "off"
    assert normalize_group_space_mode(True) == "all"
    with pytest.raises(ValueError):
        normalize_group_space_mode("bogus")


def test_action_likelihoods_update_public_focal_and_matching_group_spaces() -> None:
    public, focal, group, _ = _spaces()
    tracker = HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="p0",
        slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots),
        group_spaces=(
            _spec(group, role="channel"),
        ),
        group_space_mode="own",
    )
    assert "group:bloc" in tracker.group_spaces

    public_before = tracker.public_space.marginals()
    focal_before = tracker.focal_space.marginals()
    group_before = tracker.posterior("group:bloc")

    # Public observation updates every space, including group spaces.
    tracker.observe_public(
        ActionObservation(
            actor_id="p2",
            action="approve",
            legal_actions=("approve", "reject"),
            public_label_likelihoods={"ally": 0.9, "rival": 0.1},
            strategic_label_likelihoods={"ally": 0.85, "rival": 0.15},
        )
    )
    assert tracker.public_space.marginals() != public_before
    assert tracker.focal_space.marginals() != focal_before
    assert tracker.posterior("group:bloc") != group_before

    # Group-scoped observation updates focal + matching group, never public.
    public_mid = tracker.public_space.marginals()
    focal_mid = tracker.focal_space.marginals()
    group_mid = tracker.posterior("group:bloc")
    tracker.observe(
        ActionObservation(
            actor_id="p2",
            action="signal",
            legal_actions=("signal", "pass"),
            public_label_likelihoods={"ally": 0.7, "rival": 0.3},
            public=False,
            group_members=("p0", "p1"),
        )
    )
    assert tracker.public_space.marginals() == public_mid
    assert tracker.focal_space.marginals() != focal_mid
    assert tracker.posterior("group:bloc") != group_mid

    # A group observation whose members do not cover the space leaves it alone.
    group_mid = tracker.posterior("group:bloc")
    tracker.observe(
        ActionObservation(
            actor_id="p0",
            action="signal",
            legal_actions=("signal", "pass"),
            public_label_likelihoods={"ally": 0.7, "rival": 0.3},
            public=False,
            group_members=("p0",),
        )
    )
    assert tracker.posterior("group:bloc") == group_mid

    # A private chain observation also leaves group and public spaces untouched.
    group_mid = tracker.posterior("group:bloc")
    public_mid = tracker.public_space.marginals()
    tracker.observe(
        ActionObservation(
            actor_id="p1",
            action="whisper",
            legal_actions=("whisper", "silent"),
            public_label_likelihoods={"ally": 0.7, "rival": 0.3},
            public=False,
        )
    )
    assert tracker.posterior("group:bloc") == group_mid
    assert tracker.public_space.marginals() == public_mid


def test_group_actor_states_stay_isolated_and_shared_across_focal_views() -> None:
    public, focal_a, group, _ = _spaces()
    focal_b = ConstraintSpace.from_label_counts(
        _ENTITIES, _COUNTS, pinned_labels={"p1": ["rival"]}
    )
    asymmetric_genome = GEN0_GENOME.with_slot(
        "likelihood_modulator.py",
        """def modulate_observation(payload):
    boost = 1.8 if payload.get("observer_id") == payload.get("actor_id") else 1.0
    damp = 0.6 if not payload.get("is_novel_for_actor", True) else 1.0
    return {"evidence_sharpness": boost * damp, "strategic_bias": 1.0, "noise_blend": 0.0}
""",
    )
    spec = _spec(group, members=frozenset(_ENTITIES))
    runner = SandboxedSlotRunner(asymmetric_genome.slots)
    tracker_a = HeterogeneousBeliefTracker(
        public,
        focal_a,
        focal_id="p0",
        slot_runner=runner,
        group_spaces=(spec,),
        group_space_mode="own",
    )
    tracker_b = HeterogeneousBeliefTracker(
        public,
        focal_b,
        focal_id="p1",
        slot_runner=SandboxedSlotRunner(asymmetric_genome.slots),
        group_spaces=(spec,),
        group_space_mode="own",
    )
    assert "group:bloc" in tracker_a.group_spaces
    assert "group:bloc" in tracker_b.group_spaces

    public_observation = ActionObservation(
        actor_id="p2",
        action="approve",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"ally": 0.8, "rival": 0.2},
        strategic_label_likelihoods={"ally": 0.9, "rival": 0.1},
    )
    group_observation = ActionObservation(
        actor_id="p0",
        action="signal",
        legal_actions=("signal", "pass"),
        public_label_likelihoods={"ally": 0.6, "rival": 0.4},
        public=False,
        group_members=_ENTITIES,
    )
    for tracker in (tracker_a, tracker_b):
        tracker.observe(public_observation)
        tracker.observe(group_observation)

    # Focal views differ (different focal ids/pins), but the shared group space
    # and its per-actor L0/L1/L2 state remain bit-for-bit common knowledge.
    assert tracker_a.posterior("focal") != tracker_b.posterior("focal")
    assert tracker_a.posterior("group:bloc") == tracker_b.posterior("group:bloc")
    assert tracker_a.group_actor_states("group:bloc") == tracker_b.group_actor_states(
        "group:bloc"
    )


def test_audience_scoped_persuasion_uses_group_space_plausibility() -> None:
    entities = ("seat_0", "seat_1", "seat_2")
    counts = {"ally": 2, "rival": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    group = ConstraintSpace.from_label_counts(
        entities,
        counts,
        pinned_labels={
            "seat_0": ("ally",),
            "seat_1": ("ally",),
            "seat_2": ("rival",),
        },
    )
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    tracker = HeterogeneousBeliefTracker(
        public,
        group.copy(),
        focal_id="seat_0",
        slot_runner=runner,
        group_spaces=(
            GroupSpaceSpec(
                space_id="channel:seat_0|seat_1",
                space=group,
                members=frozenset({"seat_0", "seat_1"}),
                kind="own",
                role="channel",
                keep_when_equal=True,
            ),
        ),
        group_space_mode="own",
    )
    world = World(":memory:")
    timeline = world.timeline("main")
    try:
        planner = SpeculativeSignalingPlanner(
            timeline, "seat_0", tracker, runner, simulate_timeline=False
        )
        framer = CrediblePersuasionFramer(
            timeline, "seat_0", planner, tracker, runner
        )
        options = (
            GoalOption(
                goal_id="accuse_seat_2",
                description="Exclude seat_2",
                public_plausibility=0.0,
                focal_utility=0.9,
                evidence_entities=("seat_2",),
                target_labels=("rival",),
            ),
            GoalOption(
                goal_id="neutral_wait",
                description="Wait for public proof",
                public_plausibility=0.6,
                focal_utility=0.4,
            ),
        )
        candidates = (
            ActionCandidate(action_id="speak", actor_id="seat_0", label="Speak"),
        )
        public_brief = framer.frame(
            step=1,
            candidates=candidates,
            options=options,
            audience_space="public",
        )
        group_brief = framer.frame(
            step=1,
            candidates=candidates,
            options=options,
            audience_space="channel:seat_0|seat_1",
        )
        assert public_brief.focal_goal is not None
        assert group_brief.focal_goal is not None
        assert public_brief.focal_goal.goal_id == "neutral_wait"
        assert group_brief.focal_goal.goal_id == "accuse_seat_2"
        assert group_brief.focal_goal.public_plausibility == pytest.approx(1.0)
    finally:
        world.close()
