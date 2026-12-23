"""Tests for the heterogeneous public/focal belief filter and typed op dispatch."""

from __future__ import annotations

import pytest
from canonarc import World
from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.core.channels import SpeechActSpec
from counterarc.core.epistemic_ir import (
    ActionLikelihoodOp,
    CommitmentObservedOp,
    MarkovTransitionOp,
    SubsetConstraintOp,
    SubsetCountLikelihoodOp,
)
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.runtime.belief_tracker import (
    ActionObservation,
    HeterogeneousBeliefTracker,
)
from counterarc.runtime.genome import GEN0_GENOME


def _tracker(*, pin_focal: bool = True) -> HeterogeneousBeliefTracker:
    entities = ("seat_0", "seat_1", "seat_2", "seat_3")
    public = ConstraintSpace.from_label_counts(entities, {"good": 2, "evil": 2})
    focal = (
        ConstraintSpace.from_label_counts(
            entities,
            {"good": 2, "evil": 2},
            pinned_labels={"seat_0": ["evil"]},
        )
        if pin_focal
        else public.copy()
    )
    return HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="seat_0",
        slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots),
    )


def test_private_observations_update_only_the_focal_space() -> None:
    tracker = _tracker()
    before_public = tracker.public_space.marginals()
    before_focal = tracker.focal_space.marginals()
    tracker.observe_private_labels("seat_1", {"evil": 9.0, "good": 1.0})
    assert tracker.public_space.marginals() == before_public
    assert tracker.focal_space.marginals() != before_focal
    assert tracker.focal_space.prob_entity_label("seat_1", {"evil"}) > (
        tracker.public_space.prob_entity_label("seat_1", {"evil"})
    )


def test_public_observation_updates_both_spaces_and_actor_posteriors() -> None:
    tracker = _tracker()
    observation = ActionObservation(
        actor_id="seat_1",
        action="approve",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"evil": 0.9, "good": 0.2},
        strategic_label_likelihoods={"evil": 0.9, "good": 0.2},
        approval=True,
    )
    before_public_evil = tracker.public_space.prob_entity_label("seat_1", {"evil"})
    state = tracker.observe_public(observation)
    assert (
        tracker.public_space.prob_entity_label("seat_1", {"evil"})
        > before_public_evil
    )
    assert tracker.focal_space.prob_entity_label("seat_1", {"evil"}) > 0.0
    assert sum(state.mixture_weights) == pytest.approx(1.0)
    assert state.approval_successes == 1
    assert state.alpha > 0.5


def test_hard_private_constraint_never_touches_public_space() -> None:
    tracker = _tracker(pin_focal=False)
    before = tracker.public_space.marginals()
    applied = tracker.observe_private_constraint(
        SubsetCountConstraint(
            entities=frozenset({"seat_0", "seat_1"}),
            target_labels=frozenset({"evil"}),
            min_count=0,
            max_count=0,
            reason="public test constraint",
        )
    )
    assert applied
    assert tracker.public_space.marginals() == before
    assert tracker.focal_space.prob_entity_label("seat_1", {"evil"}) == (
        pytest.approx(0.0)
    )


def test_public_vote_bloc_repetition_does_not_distinguish_informed_good_actor() -> None:
    entities = ("seat_0", "seat_1", "seat_2")
    labels = {"informed_good": 1, "uninformed_good": 1, "evil": 1}
    public = ConstraintSpace.from_label_counts(entities, labels)
    focal = ConstraintSpace.from_label_counts(
        entities,
        labels,
        pinned_labels={"seat_0": ["informed_good", "uninformed_good"]},
    )
    tracker = HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="seat_0",
        slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots),
    )
    observation = ActionObservation(
        actor_id="seat_1",
        action="approve",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={
            "informed_good": 0.7,
            "uninformed_good": 0.7,
            "evil": 0.3,
        },
        strategic_label_likelihoods={
            "informed_good": 0.7,
            "uninformed_good": 0.7,
            "evil": 0.3,
        },
        domain_context={"seen_actions": ["reject", "reject"]},
    )
    for _ in range(3):
        tracker.observe_public(observation)
    bayes_factor = tracker.action_bayes_factor(
        observation,
        positive_labels={"informed_good"},
        negative_labels={"uninformed_good"},
    )
    assert bayes_factor == pytest.approx(1.0, rel=1e-9)


def test_calibrated_credences_write_back_through_public_canonarc_api() -> None:
    tracker = _tracker()
    tracker.observe_public(
        ActionObservation(
            actor_id="seat_1",
            action="approve",
            legal_actions=("approve", "reject"),
            public_label_likelihoods={"evil": 0.8, "good": 0.2},
        )
    )
    world = World(":memory:")
    timeline = world.timeline("main")
    try:
        updates = tracker.write_role_credences(timeline, step=1)
        assert updates
        resolved = timeline.epistemics.resolve_pov(
            [tracker.focal_id], at_step=timeline.info().head_step
        )
        assert any(
            belief.target_type == "edge"
            and belief.target_key.startswith("seat_0:inferred_role->")
            for belief in resolved
        )
    finally:
        world.close()


def test_apply_op_dispatches_typed_belief_ops_across_scopes() -> None:
    tracker = _tracker()
    public_before = tracker.public_space.marginals()
    focal_before = tracker.focal_space.marginals()

    assert tracker.apply_op(
        ActionLikelihoodOp(
            actor_id="seat_1",
            action="approve",
            legal_actions=("approve", "reject"),
            public_label_likelihoods={"evil": 0.9, "good": 0.1},
        ),
        event_scope="public",
    )
    assert tracker.public_space.marginals() != public_before
    assert tracker.focal_space.marginals() != focal_before

    # Non-public scoped action ops update focal (and matching groups) only.
    public_mid = tracker.public_space.marginals()
    assert tracker.apply_op(
        ActionLikelihoodOp(
            actor_id="seat_2",
            action="whisper",
            legal_actions=("whisper", "silent"),
            public_label_likelihoods={"evil": 0.9, "good": 0.1},
        ),
        event_scope="chain",
    )
    assert tracker.public_space.marginals() == public_mid

    assert tracker.apply_op(
        SubsetConstraintOp(
            entities=("seat_1",),
            target_labels=("evil",),
            min_count=0,
            max_count=0,
        ),
        event_scope="focal",
    )
    assert tracker.focal_space.prob_entity_label("seat_1", {"evil"}) == (
        pytest.approx(0.0)
    )

    public_before_likelihood = tracker.public_space.marginals()
    assert tracker.apply_op(
        SubsetCountLikelihoodOp(
            entities=("seat_1",),
            target_labels=("evil",),
            observed_count=0,
            event_rate=0.75,
        ),
        event_scope="public",
    )
    assert tracker.public_space.marginals() != public_before_likelihood

    public_before_markov = tracker.public_space.marginals()
    assert tracker.apply_op(
        MarkovTransitionOp(drift_rate=0.5),
        event_scope="public",
    )
    assert tracker.public_space.marginals() != public_before_markov

    assert (
        tracker.apply_op(
            CommitmentObservedOp(
                actor_id="seat_1",
                commitments=(
                    SpeechActSpec(
                        predicate="support",
                        polarity="affirm",
                        target_ids=("seat_2",),
                    ),
                ),
            ),
            event_scope="public",
        )
        is False
    )
