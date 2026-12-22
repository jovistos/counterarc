"""Tests for Core belief modulation invariants.

Verifies that likelihood modulation, telemetry ledgers, forced singleton
handling, and belief views obey the fixed Core contract.
"""

from __future__ import annotations

import pytest
from canonarc.tom import ConstraintSpace

from counterarc.core.match import observations_for_seat
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.core.types import BeliefView, TurnDecision
from counterarc.plugins.leduc.plugin import LeducEnvPlugin
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.belief_tracker import (
    ActionObservation,
    HeterogeneousBeliefTracker,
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
