"""Tests for Core belief modulation invariants.

Verifies that likelihood modulation, telemetry ledgers, forced singleton
handling, and belief views obey the fixed Core contract.
"""

from __future__ import annotations

import math

import pytest
from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.core.match import observations_for_seat
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.core.types import BeliefView, TurnDecision
from counterarc.plugins.leduc.plugin import LeducEnvPlugin
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.belief_tracker import (
    ActionObservation,
    HeterogeneousBeliefTracker,
    _ActionHistoryLedger,
)
from counterarc.runtime.genome import GEN0_GENOME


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


def test_core_tracks_rolling_telemetry_and_isolates_private_from_public_ledgers() -> None:
    # Modulator signals sharpness based on rolling telemetry fields provided by Core.
    # Note: actor_action_count is the PRIOR count before the current action (0 on 1st, 1 on 2nd).
    telemetry_modulator = """def modulate_observation(payload):
    if payload.get("actor_action_count", 0) >= 1 and payload.get("last_actor_action") == "approve":
        if payload.get("table_action_share", 0.0) > 0.5 and payload.get("likelihood_spread", 0.0) > 0.5:
            return {"evidence_sharpness": 3.0, "strategic_bias": 1.0, "noise_blend": 0.0}
    return {"evidence_sharpness": 0.25, "strategic_bias": 1.0, "noise_blend": 0.0}
"""
    genome_dyn = GEN0_GENOME.with_slot("likelihood_modulator.py", telemetry_modulator)
    genome_flat = GEN0_GENOME.with_slot(
        "likelihood_modulator.py",
        "def modulate_observation(payload):\n"
        "    return {'evidence_sharpness': 0.25, 'strategic_bias': 1.0, 'noise_blend': 0.0}\n",
    )
    tracker_dyn = _simple_tracker(genome_dyn)
    tracker_flat = _simple_tracker(genome_flat)

    obs = ActionObservation(
        actor_id="seat_1",
        action="approve",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"evil": 0.9, "good": 0.1},
    )
    # First observation: actor_action_count == 1 (both use 0.25 sharpness).
    tracker_dyn.observe_public(obs)
    tracker_flat.observe_public(obs)
    assert tracker_dyn.public_space.prob_entity_label("seat_1", {"evil"}) == pytest.approx(
        tracker_flat.public_space.prob_entity_label("seat_1", {"evil"})
    )

    # Second identical observation: Core reports actor_action_count == 2,
    # last_actor_action == "approve", table_action_share == 1.0, likelihood_spread == 0.8.
    tracker_dyn.observe_public(obs)
    tracker_flat.observe_public(obs)
    assert tracker_dyn.public_space.prob_entity_label("seat_1", {"evil"}) > (
        tracker_flat.public_space.prob_entity_label("seat_1", {"evil"}) + 0.05
    )

    # A private observation updates ONLY focal ledger, not public ledger.
    before_pub = tracker_dyn.public_space.marginals()
    tracker_dyn.observe(
        ActionObservation(
            actor_id="seat_2",
            action="whisper",
            legal_actions=("whisper", "silent"),
            public_label_likelihoods={"evil": 0.85, "good": 0.15},
            public=False,
        )
    )
    assert tracker_dyn.public_space.marginals() == before_pub


def test_forced_singleton_action_skips_update_unless_forced() -> None:
    tracker = _simple_tracker()
    before_pub = tracker.public_space.marginals()
    before_focal = tracker.focal_space.marginals()
    before_weights = tracker.actor_states.get("seat_1")

    # Singleton legal_actions with force_likelihood_update=False -> Core skips update.
    tracker.observe(
        ActionObservation(
            actor_id="seat_1",
            action="pass",
            legal_actions=("pass",),
            public_label_likelihoods={"evil": 0.95, "good": 0.05},
            public=True,
            force_likelihood_update=False,
        )
    )
    assert tracker.public_space.marginals() == before_pub
    assert tracker.focal_space.marginals() == before_focal
    assert tracker.actor_states.get("seat_1") == before_weights

    # Singleton legal_actions with force_likelihood_update=True -> Core applies update.
    tracker.observe(
        ActionObservation(
            actor_id="seat_1",
            action="speak",
            legal_actions=("speak",),
            public_label_likelihoods={"evil": 0.95, "good": 0.05},
            public=True,
            force_likelihood_update=True,
        )
    )
    assert tracker.public_space.prob_entity_label("seat_1", {"evil"}) > (
        before_pub["seat_1"]["evil"]
    )


def test_mixture_weights_are_invariant_to_evidence_sharpness() -> None:
    low_sharp = GEN0_GENOME.with_slot(
        "likelihood_modulator.py",
        "def modulate_observation(payload):\n"
        "    return {'evidence_sharpness': 0.1, 'strategic_bias': 1.0, 'noise_blend': 0.0}\n",
    )
    high_sharp = GEN0_GENOME.with_slot(
        "likelihood_modulator.py",
        "def modulate_observation(payload):\n"
        "    return {'evidence_sharpness': 3.5, 'strategic_bias': 1.0, 'noise_blend': 0.0}\n",
    )
    t_low = _simple_tracker(low_sharp)
    t_high = _simple_tracker(high_sharp)

    obs = ActionObservation(
        actor_id="seat_1",
        action="reject",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"evil": 0.85, "good": 0.25},
        strategic_label_likelihoods={"evil": 0.95, "good": 0.10},
    )
    s_low = t_low.observe_public(obs)
    s_high = t_high.observe_public(obs)

    # ActorBeliefState mixture weights use unscaled proper evidences (L0, L1, L2) -> identical!
    assert sum(s_low.mixture_weights) == pytest.approx(1.0)
    assert s_low.mixture_weights == pytest.approx(s_high.mixture_weights)
    # Meanwhile the space posterior DID respond strongly to evidence_sharpness!
    assert t_high.public_space.prob_entity_label("seat_1", {"evil"}) > (
        t_low.public_space.prob_entity_label("seat_1", {"evil"})
    )


def test_leduc_belief_view_couples_evolved_likelihood_modulator_to_candidate_equity() -> None:
    def _equity_after_opponent_raise(sharpness: float) -> float:
        genome = GEN0_GENOME.with_slot(
            "likelihood_modulator.py",
            f"def modulate_observation(payload):\n"
            f"    return {{'evidence_sharpness': {sharpness}, 'strategic_bias': 1.0, 'noise_blend': 0.0}}\n",
        )
        plugin = LeducEnvPlugin(
            {
                "variant": "standard",
                "hands": ["SQ", "SK"],
                "public_card": "SJ",
                "small_blind_player": 0,
                "seed": 0,
            }
        )
        spaces = plugin.initial_belief_spaces("player_1")
        p1 = CounterArcAgent(
            "player_1",
            genome=genome,
            seat_ids=plugin.participants(),
            public_space=spaces["public"],
            focal_space=spaces["focal"],
        )
        try:
            p1.observe(plugin.initial_observations("player_1"))
            stage0 = plugin.current_stage()
            assert stage0 is not None
            # player_0 raises strongly -> informs player_1's belief_tracker!
            events = plugin.apply(
                (TurnDecision(actor_id="player_0", stage_id=stage0.stage_id, action_id="raise"),)
            )
            p1.observe(observations_for_seat(events, "player_1"))

            bv = p1.belief_view()
            assert isinstance(bv, BeliefView)
            stage1 = plugin.current_stage()
            assert stage1 is not None
            legal = plugin.legal_actions("player_1", stage1, belief_view=bv)
            call_cand = next(c for c in legal if c.action_id == "call")
            return float(call_cand.metadata["pov_equity"])
        finally:
            p1.world.close()

    # With sharpness=0.0, player_1 ignores player_0's raise -> uniform remaining card equity.
    # With sharpness=3.0, player_1 sharply upweights strong opponent hands (Kings) -> lower Q equity!
    eq_flat = _equity_after_opponent_raise(0.0)
    eq_sharp = _equity_after_opponent_raise(3.0)
    assert eq_sharp < eq_flat - 0.05


def test_action_observation_removes_legacy_context_field() -> None:
    with pytest.raises(TypeError):
        ActionObservation(
            actor_id="seat_1",
            action="approve",
            context={"step": 1},
        )
    observation = ActionObservation(
        actor_id="seat_1",
        action="approve",
        domain_context={"step": 1},
    )
    assert not hasattr(observation, "context")
    assert observation.domain_context == {"step": 1}


def test_prior_capacity_normalized_entropy_and_constraint_pruning() -> None:
    entities = ("seat_0", "seat_1", "seat_2", "seat_3", "seat_4")
    counts = {"Merlin": 1, "Assassin": 1, "Minion": 1, "Servant": 2}
    public = ConstraintSpace.from_label_counts(entities, counts)
    focal = ConstraintSpace.from_label_counts(
        entities,
        counts,
        pinned_labels={
            "seat_0": ("Merlin",),
            "seat_1": ("Assassin", "Minion"),
            "seat_2": ("Assassin", "Minion"),
            "seat_3": ("Merlin", "Servant"),
            "seat_4": ("Merlin", "Servant"),
        },
    )
    assert public.support_size() == 60
    assert focal.support_size() == 2
    tracker = HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="seat_0",
        slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots),
    )
    entropy = tracker.entropies()
    assert entropy["public"] == pytest.approx(1.0)
    assert entropy["focal"] == pytest.approx(math.log(2.0) / math.log(60.0))
    assert entropy["focal"] < 0.20

    before = tracker.entropies()["focal"]
    constraint = SubsetCountConstraint(
        entities=frozenset({"seat_1"}),
        target_labels=frozenset({"Assassin"}),
        min_count=1,
        reason="test hard constraint",
    )
    assert tracker.apply_constraint(constraint, scope="focal")
    after = tracker.entropies()["focal"]
    assert after <= before
    assert after == pytest.approx(0.0)
    assert tracker.focal_space.support_size() == 1
    # 2-world Merlin support has capacity-normalized entropy ~0.17, so default
    # goal-inference gating (threshold 0.7) must short-circuit without a client.
    assert tracker.maybe_infer_actor_goals(None, "seat_1", None) is None


def test_modulation_payload_exposes_label_prior_surprise_and_reliability() -> None:
    tracker = _simple_tracker()
    ledger = _ActionHistoryLedger()
    for _ in range(3):
        ledger.record("seat_1", "call")
    ledger.record("seat_2", "raise")
    observation = ActionObservation(
        actor_id="seat_1",
        action="raise",
        legal_actions=("call", "raise", "fold"),
        strategic_label_likelihoods={"evil": 0.8, "good": 0.3},
        public_label_likelihoods={"evil": 0.9, "good": 0.1},
        domain_context={"round": 2},
    )
    payload = tracker._modulation_payload(
        observation,
        tracker.focal_space,
        space_kind="focal",
        observer_id=tracker.focal_id,
        ledger=ledger,
    )
    assert payload["labels"] == tuple(tracker.focal_space.labels)
    assert payload["label_likelihoods"] == {"evil": 0.8, "good": 0.3}
    assert payload["actor_prior"] == pytest.approx(
        tracker.focal_space.marginals()["seat_1"]
    )
    assert payload["actor_reliability"] == pytest.approx(3.0 / 6.0)
    assert payload["table_reliability"] == pytest.approx(4.0 / 10.0)
    # Table share of "raise" is 1/4; uniform over 3 legal actions is 1/3.
    assert payload["table_surprise"] == pytest.approx((1.0 / 3.0) - 0.25)
    # Actor has never raised (0/3) while the table baseline is 1/4.
    assert payload["consensus_excess"] == pytest.approx(-0.25)
    assert payload["is_repeat_actor"] is False
    assert payload["is_repeat_table"] is True
    assert payload["choice_freedom"] == pytest.approx(2.0 / 5.0)
    assert payload["is_actor_pinned"] is False

    public_fallback = ActionObservation(
        actor_id="seat_1",
        action="call",
        legal_actions=("call", "raise", "fold"),
        public_label_likelihoods={"evil": 0.9, "good": 0.1},
    )
    public_payload = tracker._modulation_payload(
        public_fallback,
        tracker.focal_space,
        space_kind="focal",
        observer_id=tracker.focal_id,
        ledger=ledger,
    )
    assert public_payload["label_likelihoods"] == {"evil": 0.9, "good": 0.1}
    # Table share of "call" is 3/4, below uniform surprise.
    assert public_payload["table_surprise"] == pytest.approx((1.0 / 3.0) - 0.75)
    assert public_payload["table_surprise"] < 0.0

    uniform_observation = ActionObservation(
        actor_id="seat_1",
        action="fold",
        legal_actions=("call", "raise", "fold"),
    )
    uniform_payload = tracker._modulation_payload(
        uniform_observation,
        tracker.focal_space,
        space_kind="focal",
        observer_id=tracker.focal_id,
        ledger=ledger,
    )
    assert uniform_payload["label_likelihoods"] == {"evil": 0.5, "good": 0.5}

    floored_observation = ActionObservation(
        actor_id="seat_1",
        action="fold",
        legal_actions=("call", "raise", "fold"),
        strategic_label_likelihoods={"evil": 0.0, "good": 1.0},
    )
    floored_payload = tracker._modulation_payload(
        floored_observation,
        tracker.focal_space,
        space_kind="focal",
        observer_id=tracker.focal_id,
        ledger=ledger,
    )
    assert floored_payload["label_likelihoods"]["evil"] == pytest.approx(
        tracker.likelihood_floor
    )


def _assert_marginals_equal(left, right) -> None:
    assert set(left) == set(right)
    for entity_id, distribution in left.items():
        assert distribution == pytest.approx(right[entity_id])


def _decay_genome(decay: float) -> object:
    return GEN0_GENOME.with_slot(
        "likelihood_modulator.py",
        "def modulate_observation(payload):\n"
        "    return {'evidence_sharpness': 1.0, 'strategic_bias': 1.0, "
        f"'noise_blend': 0.0, 'mixture_decay': {decay}}}\n",
    )


def test_mixture_decay_preview_parity_with_observe() -> None:
    tracker = _simple_tracker(_decay_genome(0.3))
    for index in range(2):
        tracker.observe(
            ActionObservation(
                actor_id="seat_1",
                action="approve" if index == 0 else "reject",
                legal_actions=("approve", "reject"),
                public_label_likelihoods={"evil": 0.7, "good": 0.3},
                strategic_label_likelihoods={"evil": 0.85, "good": 0.2},
            )
        )
    observation = ActionObservation(
        actor_id="seat_1",
        action="reject",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"evil": 0.6, "good": 0.4},
        strategic_label_likelihoods={"evil": 0.8, "good": 0.25},
    )
    preview = tracker.preview_public(observation)
    tracker.observe(observation)
    _assert_marginals_equal(tracker.public_space.marginals(), preview.marginals())


def _multiplier_genome(multipliers: str) -> object:
    return GEN0_GENOME.with_slot(
        "likelihood_modulator.py",
        "def modulate_observation(payload):\n"
        "    return {'evidence_sharpness': 1.0, 'strategic_bias': 1.0, "
        f"'noise_blend': 0.0, 'label_multipliers': {multipliers}}}\n",
    )


def test_label_multipliers_are_mean_preserving_and_uniform_noop() -> None:
    observation = ActionObservation(
        actor_id="seat_1",
        action="reject",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"evil": 0.4, "good": 0.6},
        strategic_label_likelihoods={"evil": 0.9, "good": 0.2},
    )
    baseline = _simple_tracker(
        GEN0_GENOME.with_slot(
            "likelihood_modulator.py",
            "def modulate_observation(payload):\n"
            "    return {'evidence_sharpness': 1.0, 'strategic_bias': 1.0, 'noise_blend': 0.0}\n",
        )
    )
    uniform = _simple_tracker(_multiplier_genome("{'evil': 3.0, 'good': 3.0}"))
    scaled_small = _simple_tracker(_multiplier_genome("{'evil': 2.0, 'good': 1.0}"))
    scaled_large = _simple_tracker(_multiplier_genome("{'evil': 4.0, 'good': 2.0}"))
    for tracker in (baseline, uniform, scaled_small, scaled_large):
        tracker.observe_public(observation)
    _assert_marginals_equal(
        uniform.public_space.marginals(), baseline.public_space.marginals()
    )
    _assert_marginals_equal(
        scaled_large.public_space.marginals(), scaled_small.public_space.marginals()
    )
    assert (
        scaled_small.public_space.marginals()["seat_1"]
        != pytest.approx(baseline.public_space.marginals()["seat_1"])
    )


def test_label_multipliers_invariant_to_unpruned_dead_worlds() -> None:
    genome = _multiplier_genome("{'evil': 2.0, 'good': 1.0}")
    constraint = SubsetCountConstraint(
        entities=frozenset({"seat_1"}),
        target_labels=frozenset({"good"}),
        min_count=1,
        reason="test focal hard constraint",
    )
    masked = _simple_tracker(genome)
    pruned = _simple_tracker(genome)
    assert masked.observe_private_constraint(constraint)
    assert pruned.apply_constraint(constraint, scope="focal", prune_dead_worlds=True)
    assert masked.focal_space.support_size() == pruned.focal_space.support_size()

    observation = ActionObservation(
        actor_id="seat_1",
        action="reject",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"evil": 0.7, "good": 0.3},
        strategic_label_likelihoods={"evil": 0.85, "good": 0.2},
    )
    masked.observe_public(observation)
    pruned.observe_public(observation)
    _assert_marginals_equal(
        masked.focal_space.marginals(), pruned.focal_space.marginals()
    )
