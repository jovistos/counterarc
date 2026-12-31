from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from canonarc import World
from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.core.channels import SpeechActSpec
from counterarc.core.epistemic_ir import (
    ActionLikelihoodOp,
    CommitmentObservedOp,
    EpistemicSeed,
    GroupSpaceKind,
    GroupSpaceRole,
    GroupSpaceSpec,
    MarkovTransitionOp,
    ObservationEvent,
    RelationalClaimOp,
    SubsetConstraintOp,
    SubsetCountLikelihoodOp,
    normalize_group_space_mode,
)
from counterarc.core.genome import (
    HarnessGenome,
)
from counterarc.core.sandbox import (
    SandboxedSlotRunner,
)
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GEN0_GENOME,
)
from counterarc.runtime.tom import (
    HeterogeneousBeliefTracker,
)
from counterarc.runtime.tom.tracker import ManagedBeliefSpace, _ActionHistoryLedger
from counterarc.suite.registry import PluginRegistry


def test_tracker_breach_rate_clamped_clears_and_l1_uses_public_space() -> None:
    space = ConstraintSpace.from_label_counts(
        ("p0", "p1", "p2"), {"alpha": 2, "beta": 1}
    )
    focal = space.copy()
    focal.apply_entity_likelihoods("p1", {"alpha": 0.99, "beta": 0.01})
    seen_recent: list[bool] = []

    class _SpyRunner:
        def call(
            self,
            slot_name: str,
            fn: str,
            payload: dict[str, Any],
            timeout_s: float | None = None,
        ) -> dict[str, float]:
            _ = (slot_name, fn, timeout_s)
            seen_recent.append(bool(payload.get("broke_recent_commitment")))
            assert 0.0 <= float(payload.get("actor_breach_rate", 0.0)) <= 1.0
            return {"evidence_sharpness": 1.0, "strategic_bias": 1.0, "noise_blend": 0.0}

    tracker = HeterogeneousBeliefTracker(
        space.copy(),
        focal,
        focal_id="p0",
        slot_runner=_SpyRunner(),  # type: ignore[arg-type]
    )
    # Record 2 breaches before any action -> breach_rates() must clamp to 1.0.
    tracker.record_breach("p1")
    tracker.record_breach("p1")
    assert tracker.breach_rates()["p1"] == pytest.approx(1.0)
    # preview_public must ignore transient breach flags and not bump _features_calls.
    before_calls = tracker._features_calls
    obs = ActionLikelihoodOp(
        actor_id="p1",
        action="act",
        legal_actions=("act", "pass"),
        public_label_likelihoods={"alpha": 0.8, "beta": 0.2},
    )
    tracker.preview_public(obs)
    assert seen_recent[-1] is False
    assert tracker._features_calls == before_calls

    # L1 synthesized component for focal_space must match public_space expectation,
    # NOT private focal_space marginals.
    _l0_f, l1_f, l2_f = tracker.raw_likelihood_components(obs, space_id="focal")
    _l0_p, l1_p, l2_p = tracker.raw_likelihood_components(obs, space_id="public")
    # Same mean_lik derived from public_space: l1 - 0.5*l2 must be identical across spaces!
    diff_f = float(l1_f[0] - 0.5 * l2_f[0])
    diff_p = float(l1_p[0] - 0.5 * l2_p[0])
    assert math.isclose(diff_f, diff_p, rel_tol=0.0, abs_tol=1e-12)

    # observe() consumes and clears transient breach flags.
    tracker.observe(obs)
    assert tracker._recent_breach_actors == set()

def _simple_tracker(genome: HarnessGenome = GEN0_GENOME) -> HeterogeneousBeliefTracker:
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

class _RecordingRunner(SandboxedSlotRunner):
    def __init__(self, slots: Mapping[str, str]) -> None:
        super().__init__(slots)
        self.payloads: list[dict[str, Any]] = []

    def call(
        self,
        slot_name: str,
        function_name: str,
        payload: Any = None,
        *,
        timeout_s: float | None = None,
        max_steps: int | None = None,
        isolate_process: bool | None = None,
    ) -> Any:
        self.payloads.append(dict(payload))
        return super().call(
            slot_name,
            function_name,
            payload,
            timeout_s=timeout_s,
            max_steps=max_steps,
            isolate_process=isolate_process,
        )

def _assert_marginals_equal(
    left: Mapping[str, Mapping[str, float]],
    right: Mapping[str, Mapping[str, float]],
) -> None:
    assert set(left) == set(right)
    for entity_id, distribution in left.items():
        assert distribution == pytest.approx(right[entity_id])

def _decay_genome(decay: float) -> HarnessGenome:
    return GEN0_GENOME.with_slot(
        "likelihood_modulator.py",
        "def modulate_observation(payload):\n"
        "    return {'evidence_sharpness': 1.0, 'strategic_bias': 1.0, "
        f"'noise_blend': 0.0, 'mixture_decay': {decay}}}\n",
    )

def _multiplier_genome(multipliers: str) -> HarnessGenome:
    return GEN0_GENOME.with_slot(
        "likelihood_modulator.py",
        "def modulate_observation(payload):\n"
        "    return {'evidence_sharpness': 1.0, 'strategic_bias': 1.0, "
        f"'noise_blend': 0.0, 'label_multipliers': {multipliers}}}\n",
    )

def test_rolling_telemetry_and_private_from_public_ledger_isolation() -> None:
    telemetry_modulator = """def modulate_observation(payload):
    if payload.get("actor_action_count", 0) >= 1 and payload.get("last_actor_action") == "approve":
        if payload.get("table_action_share", 0.0) > 0.5 and payload.get("likelihood_spread", 0.0) > 0.5:
            return {"evidence_sharpness": 3.0, "strategic_bias": 1.0, "noise_blend": 0.0}
    return {"evidence_sharpness": 0.25, "strategic_bias": 1.0, "noise_blend": 0.0}
"""
    genome_dyn = GEN0_GENOME.with_slot(
        "likelihood_modulator.py", telemetry_modulator
    )
    genome_flat = GEN0_GENOME.with_slot(
        "likelihood_modulator.py",
        "def modulate_observation(payload):\n"
        "    return {'evidence_sharpness': 0.25, 'strategic_bias': 1.0, 'noise_blend': 0.0}\n",
    )
    tracker_dyn = _simple_tracker(genome_dyn)
    tracker_flat = _simple_tracker(genome_flat)

    obs = ActionLikelihoodOp(
        actor_id="seat_1",
        action="approve",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"evil": 0.9, "good": 0.1},
    )
    # First observation: actor_action_count == 1 (both use 0.25 sharpness).
    tracker_dyn.observe(obs)
    tracker_flat.observe(obs)
    assert tracker_dyn.public_space.prob_entity_label("seat_1", {"evil"}) == (
        pytest.approx(
            tracker_flat.public_space.prob_entity_label("seat_1", {"evil"})
        )
    )

    # Second identical observation: telemetry now reports prior count >= 1,
    # last_actor_action == "approve", table_action_share == 1.0, spread == 0.8.
    tracker_dyn.observe(obs)
    tracker_flat.observe(obs)
    assert tracker_dyn.public_space.prob_entity_label("seat_1", {"evil"}) > (
        tracker_flat.public_space.prob_entity_label("seat_1", {"evil"}) + 0.05
    )

    # A private observation updates ONLY the focal ledger, not the public one.
    before_pub = tracker_dyn.public_space.marginals()
    tracker_dyn.observe(
        ActionLikelihoodOp(
            actor_id="seat_2",
            action="whisper",
            legal_actions=("whisper", "silent"),
            public_label_likelihoods={"evil": 0.85, "good": 0.15},
            scope="chain",
        )
    )
    assert tracker_dyn.public_space.marginals() == before_pub

def test_forced_singleton_action_skips_update_unless_forced() -> None:
    tracker = _simple_tracker()
    before_pub = tracker.public_space.marginals()
    before_focal = tracker.focal_space.marginals()
    before_weights = tracker.actor_states.get("seat_1")

    # Singleton legal_actions with force_likelihood_update=False -> skip.
    tracker.observe(
        ActionLikelihoodOp(
            actor_id="seat_1",
            action="pass",
            legal_actions=("pass",),
            public_label_likelihoods={"evil": 0.95, "good": 0.05},
            scope="public",
            force_likelihood_update=False,
        )
    )
    assert tracker.public_space.marginals() == before_pub
    assert tracker.focal_space.marginals() == before_focal
    assert tracker.actor_states.get("seat_1") == before_weights

    # Singleton legal_actions with force_likelihood_update=True -> update.
    tracker.observe(
        ActionLikelihoodOp(
            actor_id="seat_1",
            action="speak",
            legal_actions=("speak",),
            public_label_likelihoods={"evil": 0.95, "good": 0.05},
            scope="public",
            force_likelihood_update=True,
        )
    )
    assert tracker.public_space.prob_entity_label("seat_1", {"evil"}) > (
        before_pub["seat_1"]["evil"]
    )

def test_pinned_actor_telemetry_is_flagged_and_gen0_modulator_dampens() -> None:
    runner = _RecordingRunner(GEN0_GENOME.slots)
    entities = ("seat_0", "seat_1", "seat_2")
    counts = {"good": 2, "evil": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    focal = ConstraintSpace.from_label_counts(
        entities, counts, pinned_labels={"seat_0": ["good"]}
    )
    tracker = HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="seat_0",
        slot_runner=runner,
    )
    before_focal = tracker.focal_space.marginals()
    tracker.observe(
        ActionLikelihoodOp(
            actor_id="seat_0",
            action="approve",
            legal_actions=("approve", "reject"),
            public_label_likelihoods={"evil": 0.9, "good": 0.1},
        )
    )
    focal_payloads = [
        payload
        for payload in runner.payloads
        if payload.get("space_kind") == "focal"
        and payload.get("actor_id") == "seat_0"
    ]
    assert focal_payloads
    assert focal_payloads[0]["is_actor_pinned"] is True
    # The pinned actor's focal label cannot be moved by its own action.
    assert tracker.focal_space.marginals() == before_focal
    # GEN0 explicitly responds to the pinned flag with zero evidence sharpness.
    output = SandboxedSlotRunner(GEN0_GENOME.slots).call(
        "likelihood_modulator.py", "modulate_observation", focal_payloads[0]
    )
    assert output["evidence_sharpness"] == pytest.approx(0.0)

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

    obs = ActionLikelihoodOp(
        actor_id="seat_1",
        action="reject",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"evil": 0.85, "good": 0.25},
        strategic_label_likelihoods={"evil": 0.95, "good": 0.10},
    )
    s_low = t_low.observe(obs)
    s_high = t_high.observe(obs)

    # ActorBeliefState mixture weights use unscaled proper evidences (L0, L1,
    # L2), so sharpness must not change them.
    assert len(s_low.mixture_weights) == 3
    assert sum(s_low.mixture_weights) == pytest.approx(1.0)
    assert s_low.mixture_weights == pytest.approx(s_high.mixture_weights)
    # Meanwhile the space posterior DID respond strongly to evidence_sharpness.
    assert t_high.public_space.prob_entity_label("seat_1", {"evil"}) > (
        t_low.public_space.prob_entity_label("seat_1", {"evil"})
    )

def test_mixture_decay_preview_parity_with_observe() -> None:
    tracker = _simple_tracker(_decay_genome(0.3))
    for index in range(2):
        tracker.observe(
            ActionLikelihoodOp(
                actor_id="seat_1",
                action="approve" if index == 0 else "reject",
                legal_actions=("approve", "reject"),
                public_label_likelihoods={"evil": 0.7, "good": 0.3},
                strategic_label_likelihoods={"evil": 0.85, "good": 0.2},
            )
        )
    observation = ActionLikelihoodOp(
        actor_id="seat_1",
        action="reject",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"evil": 0.6, "good": 0.4},
        strategic_label_likelihoods={"evil": 0.8, "good": 0.25},
    )
    preview = tracker.preview_public(observation)
    tracker.observe(observation)
    _assert_marginals_equal(tracker.public_space.marginals(), preview.marginals())

def test_label_multipliers_are_mean_preserving_and_uniform_noop() -> None:
    observation = ActionLikelihoodOp(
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
        tracker.observe(observation)
    _assert_marginals_equal(
        uniform.public_space.marginals(), baseline.public_space.marginals()
    )
    _assert_marginals_equal(
        scaled_large.public_space.marginals(),
        scaled_small.public_space.marginals(),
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
    assert masked.apply_constraint(constraint, scope="chain", prune_dead_worlds=False)
    assert pruned.apply_constraint(
        constraint, scope="chain", prune_dead_worlds=True
    )
    assert masked.focal_space.support_size() == pruned.focal_space.support_size()

    observation = ActionLikelihoodOp(
        actor_id="seat_1",
        action="reject",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"evil": 0.7, "good": 0.3},
        strategic_label_likelihoods={"evil": 0.85, "good": 0.2},
    )
    masked.observe(observation)
    pruned.observe(observation)
    _assert_marginals_equal(
        masked.focal_space.marginals(), pruned.focal_space.marginals()
    )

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

def test_modulation_payload_exposes_label_prior_surprise_and_reliability() -> None:
    tracker = _simple_tracker()
    ledger = _ActionHistoryLedger()
    for _ in range(3):
        ledger.record("seat_1", "call")
    ledger.record("seat_2", "raise")
    managed = ManagedBeliefSpace(
        space_id="focal",
        space_kind="focal",
        observer_id=tracker.focal_id,
        space=tracker.focal_space,
        states=dict(tracker.actor_states),
        ledger=ledger,
    )
    observation = ActionLikelihoodOp(
        actor_id="seat_1",
        action="raise",
        legal_actions=("call", "raise", "fold"),
        strategic_label_likelihoods={"evil": 0.8, "good": 0.3},
        public_label_likelihoods={"evil": 0.9, "good": 0.1},
        domain_context={"round": 2},
    )
    payload = tracker._modulation_payload(observation, managed)
    assert payload["labels"] == tuple(tracker.focal_space.labels)
    assert payload["label_likelihoods"] == {"evil": 0.8, "good": 0.3}
    assert payload["actor_prior"] == pytest.approx(
        tracker.focal_space.marginals()["seat_1"]
    )
    assert payload["actor_reliability"] == pytest.approx(3.0 / 6.0)
    assert payload["table_reliability"] == pytest.approx(4.0 / 10.0)
    # Prior-predictive surprise blended with empirical table surprise (table_total=4, t_rel=4/10).
    prior_s1 = tracker.focal_space.marginals()["seat_1"]
    exp_ll = prior_s1["evil"] * 0.8 + prior_s1["good"] * 0.3
    expected_prior_surprise = 1.0 - (exp_ll / 0.8)
    expected_emp = (1.0 / 3.0) - 0.25
    t_rel = 4.0 / 10.0
    assert payload["expected_action_likelihood"] == pytest.approx(exp_ll)
    assert payload["prior_plausibility"] == pytest.approx(exp_ll / 0.8)
    assert payload["prior_surprise"] == pytest.approx(expected_prior_surprise)
    assert payload["table_surprise"] == pytest.approx(
        (1.0 - 0.5 * t_rel) * expected_prior_surprise + (0.5 * t_rel) * expected_emp
    )
    # Actor has never raised (0/3) while the table baseline is 1/4.
    assert payload["consensus_excess"] == pytest.approx(-0.25)
    assert payload["is_repeat_actor"] is False
    assert payload["is_repeat_table"] is True
    assert payload["choice_freedom"] == pytest.approx(2.0 / 5.0)
    assert payload["is_actor_pinned"] is False

    public_fallback = ActionLikelihoodOp(
        actor_id="seat_1",
        action="call",
        legal_actions=("call", "raise", "fold"),
        public_label_likelihoods={"evil": 0.9, "good": 0.1},
    )
    public_payload = tracker._modulation_payload(public_fallback, managed)
    assert public_payload["label_likelihoods"] == {"evil": 0.9, "good": 0.1}
    # Table share of "call" is 3/4, blended with prior-predictive surprise.
    pub_exp_ll = prior_s1["evil"] * 0.9 + prior_s1["good"] * 0.1
    pub_prior_surprise = 1.0 - (pub_exp_ll / 0.9)
    pub_emp = (1.0 / 3.0) - 0.75
    assert public_payload["table_surprise"] == pytest.approx(
        (1.0 - 0.5 * t_rel) * pub_prior_surprise + (0.5 * t_rel) * pub_emp
    )

    uniform_observation = ActionLikelihoodOp(
        actor_id="seat_1",
        action="fold",
        legal_actions=("call", "raise", "fold"),
    )
    uniform_payload = tracker._modulation_payload(uniform_observation, managed)
    assert uniform_payload["label_likelihoods"] == {"evil": 0.5, "good": 0.5}

    floored_observation = ActionLikelihoodOp(
        actor_id="seat_1",
        action="fold",
        legal_actions=("call", "raise", "fold"),
        strategic_label_likelihoods={"evil": 0.0, "good": 1.0},
    )
    floored_payload = tracker._modulation_payload(floored_observation, managed)
    assert floored_payload["label_likelihoods"]["evil"] == pytest.approx(
        tracker.likelihood_floor
    )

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
    kind: GroupSpaceKind = "own",
    role: GroupSpaceRole = "ally_audience",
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
    tracker.observe(
        ActionLikelihoodOp(
            actor_id="p2",
            action="approve",
            legal_actions=("approve", "reject"),
            public_label_likelihoods={"ally": 0.9, "rival": 0.1},
            strategic_label_likelihoods={"ally": 0.85, "rival": 0.15},
            scope="public",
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
        ActionLikelihoodOp(
            actor_id="p2",
            action="signal",
            legal_actions=("signal", "pass"),
            public_label_likelihoods={"ally": 0.7, "rival": 0.3},
            scope="group",
            group_members=("p0", "p1"),
        )
    )
    assert tracker.public_space.marginals() == public_mid
    assert tracker.focal_space.marginals() != focal_mid
    assert tracker.posterior("group:bloc") != group_mid

    # A group observation whose members do not cover the space leaves it alone.
    group_mid = tracker.posterior("group:bloc")
    tracker.observe(
        ActionLikelihoodOp(
            actor_id="p0",
            action="signal",
            legal_actions=("signal", "pass"),
            public_label_likelihoods={"ally": 0.7, "rival": 0.3},
            scope="group",
            group_members=("p0",),
        )
    )
    assert tracker.posterior("group:bloc") == group_mid

    # A private chain observation also leaves group and public spaces untouched.
    group_mid = tracker.posterior("group:bloc")
    public_mid = tracker.public_space.marginals()
    tracker.observe(
        ActionLikelihoodOp(
            actor_id="p1",
            action="whisper",
            legal_actions=("whisper", "silent"),
            public_label_likelihoods={"ally": 0.7, "rival": 0.3},
            scope="chain",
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

    public_observation = ActionLikelihoodOp(
        actor_id="p2",
        action="approve",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"ally": 0.8, "rival": 0.2},
        strategic_label_likelihoods={"ally": 0.9, "rival": 0.1},
        scope="public",
    )
    group_observation = ActionLikelihoodOp(
        actor_id="p0",
        action="signal",
        legal_actions=("signal", "pass"),
        public_label_likelihoods={"ally": 0.6, "rival": 0.4},
        scope="group",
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
    tracker.observe(
        ActionLikelihoodOp(
            actor_id="seat_1",
            action="private_clue",
            legal_actions=("private_clue", "other"),
            strategic_label_likelihoods={"evil": 0.9, "good": 0.1},
            scope="chain",
        )
    )
    assert tracker.public_space.marginals() == before_public
    assert tracker.focal_space.marginals() != before_focal
    assert tracker.focal_space.prob_entity_label("seat_1", {"evil"}) > (
        tracker.public_space.prob_entity_label("seat_1", {"evil"})
    )

def test_public_observation_updates_both_spaces_and_actor_posteriors() -> None:
    tracker = _tracker()
    observation = ActionLikelihoodOp(
        actor_id="seat_1",
        action="approve",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"evil": 0.9, "good": 0.2},
        strategic_label_likelihoods={"evil": 0.9, "good": 0.2},
        approval=True,
        scope="public",
    )
    before_public_evil = tracker.public_space.prob_entity_label("seat_1", {"evil"})
    state = tracker.observe(observation)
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
    applied = tracker.apply_constraint(
        SubsetCountConstraint(
            entities=frozenset({"seat_0", "seat_1"}),
            target_labels=frozenset({"evil"}),
            min_count=0,
            max_count=0,
            reason="public test constraint",
        ),
        scope="chain",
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
    observation = ActionLikelihoodOp(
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
        scope="public",
    )
    for _ in range(3):
        tracker.observe(observation)
    marginals = tracker.posterior("focal")["seat_1"]
    assert marginals["informed_good"] == pytest.approx(
        marginals["uninformed_good"], rel=1e-9
    )

def test_calibrated_credences_write_back_through_public_canonarc_api() -> None:
    tracker = _tracker()
    tracker.observe(
        ActionLikelihoodOp(
            actor_id="seat_1",
            action="approve",
            legal_actions=("approve", "reject"),
            public_label_likelihoods={"evil": 0.8, "good": 0.2},
            scope="public",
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
        is True
    )
    assert tracker.commitment_counts("focal")["seat_1"] == 1
    assert tracker.commitment_counts("public")["seat_1"] == 1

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

def test_observe_snapshots_pre_step_public_anchor_for_group_spaces() -> None:
    """Group spaces must compute L1 consensus against pre-step public_space."""
    public, focal, group = _three_seat_spaces()
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    spec = GroupSpaceSpec(
        space_id="group:bloc",
        space=group,
        members=frozenset({"p0", "p1"}),
        kind="own",
        role="ally_audience",
    )
    tracker = HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="p0",
        slot_runner=runner,
        group_spaces=(spec,),
        group_space_mode="all",
    )
    op = ActionLikelihoodOp(
        actor_id="p2",
        action="vote",
        legal_actions=("vote", "pass"),
        public_label_likelihoods={"ally": 0.85, "rival": 0.15},
        scope="public",
    )
    # Preview of group:bloc uses pre-step public_space for L1 consensus.
    expected_group = tracker.preview_space("group:bloc", op)
    tracker.observe(op)
    actual_marg = tracker.posterior("group:bloc")
    expected_marg = expected_group.marginals()
    assert set(actual_marg) == set(expected_marg)
    for entity_id, dist in expected_marg.items():
        assert actual_marg[entity_id] == pytest.approx(dist)

def test_preview_space_and_shifts_are_visibility_gated() -> None:
    """Private or non-matching group ops must not mutate or shift non-receiving group spaces."""
    public, focal, group = _three_seat_spaces()
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    spec = GroupSpaceSpec(
        space_id="group:bloc",
        space=group,
        members=frozenset({"p0", "p1"}),
        kind="own",
        role="adversary_observer",
    )
    tracker = HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="p0",
        slot_runner=runner,
        group_spaces=(spec,),
        group_space_mode="all",
    )
    before = tracker.posterior("group:bloc")

    private_op = ActionLikelihoodOp(
        actor_id="p2",
        action="secret",
        legal_actions=("secret", "quiet"),
        public_label_likelihoods={"ally": 0.9, "rival": 0.1},
        scope="chain",
    )
    assert tracker.preview_space("group:bloc", private_op).marginals() == before
    assert tracker.space_shift("group:bloc", private_op) == 0.0
    assert tracker.space_exposure_shift("group:bloc", private_op) == 0.0

    non_matching_group_op = ActionLikelihoodOp(
        actor_id="p2",
        action="dm",
        legal_actions=("dm", "quiet"),
        public_label_likelihoods={"ally": 0.9, "rival": 0.1},
        scope="group",
        group_members=("p0", "p2"),
    )
    assert tracker.preview_space("group:bloc", non_matching_group_op).marginals() == before
    assert tracker.space_shift("group:bloc", non_matching_group_op) == 0.0
    assert tracker.space_exposure_shift("group:bloc", non_matching_group_op) == 0.0

def test_apply_op_clamps_default_public_op_to_private_envelope() -> None:
    """Default scope='public' on ActionLikelihoodOp inside a private event must never leak."""
    public, focal, _ = _three_seat_spaces()
    tracker = HeterogeneousBeliefTracker(
        public,
        focal,
        focal_id="p0",
        slot_runner=SandboxedSlotRunner(GEN0_GENOME.slots),
    )
    pub_before = tracker.public_space.marginals()
    foc_before = tracker.focal_space.marginals()
    # Notice op.scope defaults to "public", while event_scope is "chain".
    op = ActionLikelihoodOp(
        actor_id="p2",
        action="peek",
        legal_actions=("peek", "skip"),
        public_label_likelihoods={"ally": 0.95, "rival": 0.05},
    )
    assert op.scope == "public"
    assert tracker.apply_op(op, event_scope="chain")
    assert tracker.public_space.marginals() == pub_before
    assert tracker.focal_space.marginals() != foc_before

def _make_runner() -> SandboxedSlotRunner:
    return SandboxedSlotRunner(
        GEN0_GENOME.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )

@pytest.mark.parametrize("env_name", ["avalon", "decrypto", "leduc", "welfare_diplomacy"])
def test_tracker_snapshot_restore_fork_bitwise_identical_all_plugins(env_name: str) -> None:
    package = PluginRegistry().get(env_name)
    presets = package.default_presets(1, 0)
    env = package.env_factory(presets[0], 0)
    seats = env.participants()
    focal = seats[0]
    seed = env.epistemic_seed(focal)
    assert isinstance(seed.public_space, ConstraintSpace)
    assert isinstance(seed.focal_space, ConstraintSpace)

    tracker = HeterogeneousBeliefTracker(
        seed.public_space,
        seed.focal_space,
        focal_id=focal,
        slot_runner=_make_runner(),
        actor_ids=seats,
        group_spaces=seed.group_spaces,
        group_space_mode="all",
    )
    labels = tuple(seed.public_space.labels)
    if len(labels) >= 2:
        obs = ActionLikelihoodOp(
            actor_id=seats[1],
            action="act_a",
            legal_actions=("act_a", "act_b"),
            public_label_likelihoods={labels[0]: 0.8, labels[1]: 0.2},
            strategic_label_likelihoods={labels[0]: 0.85, labels[1]: 0.15},
            scope="public",
        )
    else:
        obs = ActionLikelihoodOp(
            actor_id=seats[1],
            action="act_a",
            legal_actions=("act_a", "act_b"),
            scope="public",
        )

    # Apply a hard pruning constraint if possible on focal space so pruned indices exist.
    if isinstance(tracker.focal_space, ConstraintSpace) and len(labels) >= 2:
        tracker.apply_constraint(
            SubsetCountConstraint(
                entities=frozenset({seats[0]}),
                target_labels=frozenset(labels[:-1]),
                min_count=1,
                max_count=1,
                reason="prune_test",
            ),
            scope="chain",
            prune_dead_worlds=True,
        )

    snap = tracker.snapshot()
    forked = tracker.fork()
    payload_before = tracker._modulation_payload(obs, tracker._spaces["focal"])

    tracker.record_breach(seats[1])
    tracker.observe(obs)
    pub_after_1 = tracker.public_space.log_weights.copy()
    foc_after_1 = tracker.focal_space.log_weights.copy()
    grp_after_1 = {
        gid: space.log_weights.copy() for gid, space in tracker.group_spaces.items()
    }

    tracker.restore(snap)
    payload_restored = tracker._modulation_payload(obs, tracker._spaces["focal"])
    assert payload_restored == payload_before

    tracker.record_breach(seats[1])
    tracker.observe(obs)
    assert np.array_equal(tracker.public_space.log_weights, pub_after_1)
    assert np.array_equal(tracker.focal_space.log_weights, foc_after_1)
    for gid, arr in grp_after_1.items():
        assert np.array_equal(tracker.group_spaces[gid].log_weights, arr)

    # Forked clone must be completely isolated from the original.
    forked.record_breach(seats[1])
    forked.observe(obs)
    assert np.array_equal(forked.public_space.log_weights, pub_after_1)
    assert np.array_equal(forked.focal_space.log_weights, foc_after_1)

def test_p0_2_chain_relational_claim_never_leaks_into_group_or_public_spaces() -> None:
    seats = ("p0", "p1", "p2")
    base_space = ConstraintSpace.from_label_counts(
        seats, {"alpha": 2, "beta": 1}
    )
    group_spec = GroupSpaceSpec(
        space_id="group:p0_p1",
        space=base_space.copy(),
        members=frozenset({"p0", "p1"}),
        keep_when_equal=True,
    )
    agent = CounterArcAgent(
        "p0",
        seat_ids=seats,
        group_space_mode="all",
        enable_claim_updates=True,
    )
    agent.initialize_epistemics(
        EpistemicSeed(
            public_space=base_space.copy(),
            focal_space=base_space.copy(),
            group_spaces=(group_spec,),
        )
    )
    assert agent.belief_tracker is not None
    pub_before = agent.belief_tracker.posterior("public")
    grp_before = agent.belief_tracker.posterior("group:p0_p1")
    foc_before = agent.belief_tracker.posterior("focal")

    claim = RelationalClaimOp(
        speaker_id="p1",
        target_id="p2",
        claim_kind="accuse",
        polarity="deny",
        target_labels=("beta",),
        informed_likelihoods={"alpha": (1.8, 0.4), "beta": (0.5, 1.5)},
        scope="public",
    )
    private_event = ObservationEvent(
        event_id="priv_claim_0",
        step=1,
        scope="chain",
        chain=("p0", "p1"),
        summary="Private chain claim.",
        epistemic_ops=(claim,),
    )
    agent.observe((private_event,))

    assert agent.belief_tracker.posterior("public") == pub_before
    assert agent.belief_tracker.posterior("group:p0_p1") == grp_before
    assert agent.belief_tracker.posterior("focal") != foc_before

    # Direct call to apply_relational_claim with event_scope="chain" and non-empty
    # event_group must also remain strictly chain-scoped.
    agent.belief_tracker.apply_relational_claim(
        claim,
        event_scope="chain",
        event_group=("p0", "p1"),
    )
    assert agent.belief_tracker.posterior("group:p0_p1") == grp_before
