from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from canonarc import World
from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.archive.rung0_gate import canonical_genome_hash
from counterarc.cli import build_parser
from counterarc.core.channels import TurnDecision, UtteranceSubmission
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    EpistemicSeed,
    FragileRoleSurvivalSpec,
    GoalOption,
    GroupSpaceSpec,
    OutcomeBranchSpec,
    PointLeafSpec,
    RelationalClaimOp,
)
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.plugins.avalon.appraisal import proposal_branches
from counterarc.plugins.avalon.env import AvalonEnvPlugin
from counterarc.plugins.avalon.epistemics import EVIL_LABELS, good_fragile_survival
from counterarc.plugins.avalon.package import PACKAGE as AVALON_PACKAGE
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.persuasion import CrediblePersuasionFramer
from counterarc.runtime.planner import SpeculativeSignalingPlanner
from counterarc.runtime.schema import GEN0_GENOME
from counterarc.runtime.selector import FrontierActionSelector
from counterarc.runtime.tom import (
    HeterogeneousBeliefTracker,
    identification_risk,
)


def _avalon_5p() -> AvalonEnvPlugin:
    return AvalonEnvPlugin(
        {
            "num_players": 5,
            "quest_leader": 0,
            "role_names": ["Merlin", "Servant", "Servant", "Assassin", "Minion"],
        },
        seed=0,
    )

def _avalon_7p_mordred() -> AvalonEnvPlugin:
    return AvalonEnvPlugin(
        {
            "num_players": 7,
            "quest_leader": 0,
            "role_names": [
                "Merlin",
                "Percival",
                "Servant",
                "Servant",
                "Morgana",
                "Mordred",
                "Assassin",
            ],
        },
        seed=0,
    )

def _avalon_7p_oberon() -> AvalonEnvPlugin:
    return AvalonEnvPlugin(
        {
            "num_players": 7,
            "quest_leader": 0,
            "role_names": [
                "Merlin",
                "Percival",
                "Servant",
                "Servant",
                "Morgana",
                "Oberon",
                "Assassin",
            ],
        },
        seed=0,
    )

def test_gen0_genome_hash_frozen() -> None:
    assert canonical_genome_hash(GEN0_GENOME).startswith("b0435c9c04a4")

def test_default_group_space_modes_enabled_for_avalon() -> None:
    assert AVALON_PACKAGE.default_group_space_mode == "all"
    agent = CounterArcAgent("seat_0", seat_ids=("seat_0", "seat_1"))
    assert agent.group_space_mode == "all"
    parser = build_parser()
    args = parser.parse_args(["crossplay", "--env", "avalon"])
    assert args.group_spaces == "all"
    args_off = parser.parse_args(
        ["crossplay", "--env", "avalon", "--group-spaces", "off"]
    )
    assert args_off.group_spaces == "off"
    args_own = parser.parse_args(
        ["crossplay", "--env", "avalon", "--group-spaces", "own"]
    )
    assert args_own.group_spaces == "own"

def test_partial_adversary_projection_mordred_and_oberon_zero_leak() -> None:
    # 7p Mordred: seat_0 is Merlin, sees Morgana (seat_4) and Assassin (seat_6),
    # must NOT learn Mordred (seat_5).
    env_mordred = _avalon_7p_mordred()
    merlin_specs = env_mordred.group_space_specs("seat_0")
    assert len(merlin_specs) == 1
    spec = merlin_specs[0]
    assert spec.space_id == "projected:informed_evil"
    assert spec.kind == "projected"
    assert spec.role == "adversary_observer"
    assert spec.members == frozenset({"seat_4", "seat_6"})
    marginals = spec.space.marginals()
    for known in ("seat_4", "seat_6"):
        assert sum(marginals[known].get(lbl, 0.0) for lbl in EVIL_LABELS) == pytest.approx(1.0)
    # Mordred (seat_5) must remain indistinguishable from unpinned Good seats in
    # Merlin's projected adversary observer space.
    p_mordred_at_5 = marginals["seat_5"].get("Mordred", 0.0)
    p_mordred_at_2 = marginals["seat_2"].get("Mordred", 0.0)
    assert p_mordred_at_5 == pytest.approx(p_mordred_at_2, abs=1e-9)
    assert p_mordred_at_5 < 0.5
    # Percival and Servant do NOT receive projected:informed_evil.
    assert env_mordred.group_space_specs("seat_1") == ()
    assert env_mordred.group_space_specs("seat_2") == ()
    # Informed Evil still receives group:informed_evil ally_audience.
    evil_specs = env_mordred.group_space_specs("seat_4")
    assert len(evil_specs) == 1
    assert evil_specs[0].space_id == "group:informed_evil"
    assert evil_specs[0].kind == "own"
    assert evil_specs[0].role == "ally_audience"

    # 7p Oberon: seat_0 (Merlin) sees all 3 Evil seats (4, 5, 6), must NOT
    # distinguish which of those 3 is Oberon.
    env_oberon = _avalon_7p_oberon()
    oberon_merlin_specs = env_oberon.group_space_specs("seat_0")
    assert len(oberon_merlin_specs) == 1
    ospec = oberon_merlin_specs[0]
    assert ospec.space_id == "projected:informed_evil"
    assert ospec.role == "adversary_observer"
    assert ospec.members == frozenset({"seat_4", "seat_5", "seat_6"})
    omarg = ospec.space.marginals()
    assert omarg["seat_5"].get("Oberon", 0.0) == pytest.approx(
        omarg["seat_4"].get("Oberon", 0.0), abs=1e-9
    )
    assert omarg["seat_5"].get("Oberon", 0.0) == pytest.approx(
        omarg["seat_6"].get("Oberon", 0.0), abs=1e-9
    )
    # Oberon seat itself gets no group spaces.
    assert env_oberon.group_space_specs("seat_5") == ()

def test_conditioned_likelihood_round1_adversary_exposure_and_zero_leak() -> None:
    env = _avalon_5p()
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    # Build trackers for Merlin (seat_0), Servant (seat_1), and Assassin (seat_3).
    trackers = {}
    for seat in ("seat_0", "seat_1", "seat_3"):
        seed = env.epistemic_seed(seat)
        assert isinstance(seed.public_space, ConstraintSpace)
        assert isinstance(seed.focal_space, ConstraintSpace)
        trackers[seat] = HeterogeneousBeliefTracker(
            seed.public_space,
            seed.focal_space,
            focal_id=seat,
            slot_runner=runner,
            group_spaces=seed.group_spaces,
            group_space_mode="all",
        )
    merlin_tracker = trackers["seat_0"]
    assert "projected:informed_evil" in merlin_tracker.group_spaces

    # Construct a Round-1 team vote op where seat_0 (Merlin) rejects a Spy-tainted
    # team (seat_1, seat_3).
    op = ActionLikelihoodOp(
        actor_id="seat_0",
        action="reject",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={
            "Merlin": 0.60,
            "Servant": 0.60,
            "Assassin": 0.54,
            "Minion": 0.54,
        },
        condition_entities=("seat_1", "seat_3"),
        condition_labels=tuple(sorted(EVIL_LABELS)),
        conditioned_label_likelihoods={
            0: {"Merlin": 0.22, "Servant": 0.60, "Assassin": 0.76, "Minion": 0.76},
            1: {"Merlin": 0.90, "Servant": 0.60, "Assassin": 0.22, "Minion": 0.22},
        },
        exposure_labels=tuple(sorted(EVIL_LABELS | {"Merlin"})),
        scope="public",
    )
    pub_shift = merlin_tracker.self_exposure_shift(op)
    adv_shift = merlin_tracker.space_exposure_shift("projected:informed_evil", op)
    # In the Assassin's observer space (where seat_3 is pinned Evil), rejecting
    # tainted (seat_1, seat_3) produces a strictly higher exposure shift and a
    # strictly larger Merlin posterior jump than the unpinned public space.
    assert adv_shift > pub_shift
    pub_before_m = merlin_tracker.posterior("public")["seat_0"]["Merlin"]
    adv_before_m = merlin_tracker.posterior("projected:informed_evil")["seat_0"]["Merlin"]
    pub_after_m = merlin_tracker.preview_public(op).marginals()["seat_0"]["Merlin"]
    adv_after_m = merlin_tracker.preview_space("projected:informed_evil", op).marginals()["seat_0"]["Merlin"]
    assert (adv_after_m - adv_before_m) > (pub_after_m - pub_before_m)

    # On a clean team (seat_1, seat_2), rejecting LOWERS Merlin posterior in the
    # Assassin's observer space (k=0), whereas public_space cannot distinguish it.
    op_clean = ActionLikelihoodOp(
        actor_id="seat_0",
        action="reject",
        legal_actions=("approve", "reject"),
        condition_entities=("seat_1", "seat_2"),
        condition_labels=tuple(sorted(EVIL_LABELS)),
        conditioned_label_likelihoods={
            0: {"Merlin": 0.22, "Servant": 0.60, "Assassin": 0.76, "Minion": 0.76},
            1: {"Merlin": 0.90, "Servant": 0.60, "Assassin": 0.22, "Minion": 0.22},
        },
        exposure_labels=tuple(sorted(EVIL_LABELS | {"Merlin"})),
        scope="public",
    )
    adv_clean_m = merlin_tracker.preview_space("projected:informed_evil", op_clean).marginals()["seat_0"]["Merlin"]
    assert adv_clean_m < adv_before_m

    # Verify conditioned likelihood clamps k > k_max (k=2) identically to k=k_max (k=1).
    shared_table = {
        0: {"Merlin": 0.20, "Servant": 0.60, "Assassin": 0.80, "Minion": 0.80},
        1: {"Merlin": 0.90, "Servant": 0.60, "Assassin": 0.20, "Minion": 0.20},
    }
    op_one_evil = ActionLikelihoodOp(
        actor_id="seat_0",
        action="reject",
        legal_actions=("approve", "reject"),
        condition_entities=("seat_1", "seat_3"),
        condition_labels=tuple(sorted(EVIL_LABELS)),
        conditioned_label_likelihoods=shared_table,
        scope="public",
    )
    op_two_evil = ActionLikelihoodOp(
        actor_id="seat_0",
        action="reject",
        legal_actions=("approve", "reject"),
        condition_entities=("seat_3", "seat_4"),
        condition_labels=tuple(sorted(EVIL_LABELS)),
        conditioned_label_likelihoods=shared_table,
        scope="public",
    )
    adv_one = merlin_tracker.preview_space("projected:informed_evil", op_one_evil).marginals()["seat_0"]["Merlin"]
    adv_two = merlin_tracker.preview_space("projected:informed_evil", op_two_evil).marginals()["seat_0"]["Merlin"]
    adv_before = merlin_tracker.posterior("projected:informed_evil")["seat_0"]["Merlin"]
    assert adv_two > adv_before + 0.04
    assert adv_two == pytest.approx(adv_one, abs=1e-9)

    # Zero-leak invariance: applying the same public op updates public_space
    # identically across Merlin, Servant, and Assassin trackers.
    for tracker in trackers.values():
        assert tracker.apply_op(op, event_scope="public")
    pub_merlin = trackers["seat_0"].public_space.marginals()
    pub_servant = trackers["seat_1"].public_space.marginals()
    pub_assassin = trackers["seat_3"].public_space.marginals()
    for seat in env.participants():
        for lbl in pub_merlin[seat]:
            assert pub_merlin[seat][lbl] == pytest.approx(pub_servant[seat][lbl], abs=1e-12)
            assert pub_merlin[seat][lbl] == pytest.approx(pub_assassin[seat][lbl], abs=1e-12)

    # L1_public component computed on focal_space must match public_space marginals
    # (never leak focal pins into L1).
    _, l1_merlin, _ = trackers["seat_0"].raw_likelihood_components(op, space_id="focal")
    _, l1_servant, _ = trackers["seat_1"].raw_likelihood_components(op, space_id="focal")
    # Compare per-label unique values of L1 across the two trackers.
    for label_idx, _label in enumerate(trackers["seat_0"].public_space.labels):
        m_col = trackers["seat_0"].focal_space.label_matrix[:, 0] == label_idx
        s_col = trackers["seat_1"].focal_space.label_matrix[:, 0] == label_idx
        if bool(m_col.any()) and bool(s_col.any()):
            assert np.allclose(l1_merlin[m_col], l1_merlin[m_col][0], atol=1e-12)
            assert np.allclose(l1_servant[s_col], l1_servant[s_col][0], atol=1e-12)
            assert float(l1_merlin[m_col][0]) == pytest.approx(
                float(l1_servant[s_col][0]), abs=1e-12
            )

def test_conditioned_likelihood_retroactive_inference_after_quest_reveal() -> None:
    entities = ("seat_0", "seat_1", "seat_2", "seat_3", "seat_4")
    counts = {"Merlin": 1, "Servant": 2, "Assassin": 1, "Minion": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    tracker = HeterogeneousBeliefTracker(
        public, public.copy(), focal_id="seat_1", slot_runner=runner
    )
    # Round 1: seat_0 rejects team (seat_2, seat_3).
    reject_op = ActionLikelihoodOp(
        actor_id="seat_0",
        action="reject",
        legal_actions=("approve", "reject"),
        condition_entities=("seat_2", "seat_3"),
        condition_labels=("Assassin", "Minion"),
        conditioned_label_likelihoods={
            0: {"Merlin": 0.20, "Servant": 0.60, "Assassin": 0.75, "Minion": 0.75},
            1: {"Merlin": 0.90, "Servant": 0.60, "Assassin": 0.20, "Minion": 0.20},
        },
        scope="public",
    )
    tracker.apply_op(reject_op, event_scope="public")
    p_merlin_before_reveal = tracker.posterior("public")["seat_0"]["Merlin"]

    # Later quest reveals seat_3 is definitely Evil! Because joint worlds
    # coupled seat_0=Merlin with seat_3 in Evil, seat_0's Merlin posterior jumps.
    tracker.apply_constraint(
        SubsetCountConstraint(
            entities=frozenset({"seat_3"}),
            target_labels=frozenset({"Assassin", "Minion"}),
            min_count=1,
            max_count=1,
            reason="revealed tainted quest",
        ),
        scope="public",
    )
    p_merlin_after_reveal = tracker.posterior("public")["seat_0"]["Merlin"]
    assert p_merlin_after_reveal > p_merlin_before_reveal + 0.05

def test_avalon_proposal_and_vote_emit_conditioned_ops_and_survival_specs() -> None:
    env = _avalon_5p()
    # Skip initial discussion turns to reach team_proposal.
    stage = env.current_stage()
    while stage is not None and stage.domain_context.get("phase") == "discussion":
        actor = stage.actor_ids[0]

        env.apply(
            (
                TurnDecision(
                    stage_id=stage.stage_id,
                    actor_id=actor,
                    action_id="speak",
                    utterance=UtteranceSubmission(
                        channel_id="discussion", text="Ready."
                    ),
                ),
            )
        )
        stage = env.current_stage()

    assert stage is not None and stage.domain_context.get("phase") == "team_proposal"
    leader = stage.actor_ids[0]  # seat_0 is Merlin (Good)
    cands = env.legal_actions(leader, stage)
    assert cands
    for cand in cands:
        assert cand.signaling_preview is not None
        assert cand.signaling_preview.condition_entities
        assert cand.signaling_preview.condition_labels == tuple(sorted(EVIL_LABELS))
        assert cand.signaling_preview.conditioned_label_likelihoods is not None
        assert set(cand.signaling_preview.conditioned_label_likelihoods) == {0, 1}
        for branch in cand.outcome_branches:
            assert branch.fragile_survival is not None
            assert branch.fragile_survival.target_labels == ("Merlin",)
            assert branch.fragile_survival.weight == pytest.approx(0.15)

    # Check match-point weight (good_successes == 2 -> 0.85, good_successes == 1 -> 0.35).
    env.env.quest_results = [True]
    surv1 = good_fragile_survival(env.env)
    assert surv1 is not None and surv1.weight == pytest.approx(0.35)
    env.env.quest_results = [True, True]
    surv2 = good_fragile_survival(env.env)
    assert surv2 is not None and surv2.weight == pytest.approx(0.85)
    # Evil seat gets no fragile_survival discount.
    evil_branches = proposal_branches(
        env.env,
        env.participants(),
        env._focal_spaces,
        actor="seat_3",
        team=("seat_3", "seat_1"),
        approval_probability=0.5,
    )
    assert all(b.fragile_survival is None for b in evil_branches)

    # Apply proposal and verify emitted ObservationEvent carries conditioned op.
    prop_events = env.apply(
        (TurnDecision(stage_id=stage.stage_id, actor_id=leader, action_id=cands[0].action_id),)
    )
    prop_op = prop_events[0].epistemic_ops[0]
    assert isinstance(prop_op, ActionLikelihoodOp)
    assert prop_op.condition_entities
    assert prop_op.conditioned_label_likelihoods is not None

    # Apply team vote and verify emitted ObservationEvent carries conditioned ops.
    vote_stage = env.current_stage()
    assert vote_stage is not None and vote_stage.domain_context.get("phase") == "team_vote"
    vote_cands = env.legal_actions("seat_0", vote_stage)
    assert all(
        c.signaling_preview is not None
        and c.signaling_preview.conditioned_label_likelihoods is not None
        for c in vote_cands
    )
    vote_events = env.apply(
        tuple(
            TurnDecision(stage_id=vote_stage.stage_id, actor_id=seat, action_id="approve")
            for seat in vote_stage.actor_ids
        )
    )
    vote_ops = vote_events[0].epistemic_ops
    assert len(vote_ops) == 5
    assert all(
        isinstance(op, ActionLikelihoodOp)
        and op.conditioned_label_likelihoods is not None
        for op in vote_ops
    )

def test_fragile_survival_merlin_camouflage_and_servant_decoy() -> None:
    entities = ("seat_0", "seat_1", "seat_2", "seat_3")
    counts = {"Merlin": 1, "Servant": 2, "Assassin": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    surv_spec = FragileRoleSurvivalSpec(
        target_labels=("Merlin",), weight=0.85, baseline_utility=0.0
    )

    def _make_candidates(actor_id: str) -> tuple[ActionCandidate, ActionCandidate]:
        # Action "loud": strongly increases P_obs(actor_id=Merlin).
        # Action "quiet": leaves P_obs(actor_id=Merlin) flat.
        loud_op = ActionLikelihoodOp(
            actor_id=actor_id,
            action="loud",
            legal_actions=("loud", "quiet"),
            public_label_likelihoods={
                "Merlin": 0.90,
                "Servant": 0.15,
                "Assassin": 0.15,
            },
            scope="public",
        )
        quiet_op = ActionLikelihoodOp(
            actor_id=actor_id,
            action="quiet",
            legal_actions=("loud", "quiet"),
            public_label_likelihoods={
                "Merlin": 0.50,
                "Servant": 0.50,
                "Assassin": 0.50,
            },
            scope="public",
        )
        leaf = PointLeafSpec(value=1.0, confidence=1.0, support=1.0, risk=0.0)
        return (
            ActionCandidate(
                action_id="loud",
                actor_id=actor_id,
                label="Loud exposing action",
                signaling_preview=loud_op,
                outcome_branches=(
                    OutcomeBranchSpec(
                        outcome="win",
                        probability=1.0,
                        terminal=True,
                        terminal_utility=1.0,
                        leaf=leaf,
                        fragile_survival=surv_spec,
                    ),
                ),
            ),
            ActionCandidate(
                action_id="quiet",
                actor_id=actor_id,
                label="Quiet blending action",
                signaling_preview=quiet_op,
                outcome_branches=(
                    OutcomeBranchSpec(
                        outcome="win",
                        probability=1.0,
                        terminal=True,
                        terminal_utility=1.0,
                        leaf=leaf,
                        fragile_survival=surv_spec,
                    ),
                ),
            ),
        )

    world = World(":memory:")
    timeline = world.timeline("main")
    try:
        # 1) Merlin (seat_0 pinned Merlin, adversary observer pins seat_3=Assassin).
        merlin_focal = ConstraintSpace.from_label_counts(
            entities, counts, pinned_labels={"seat_0": ("Merlin",), "seat_3": ("Assassin",)}
        )
        adv_space = ConstraintSpace.from_label_counts(
            entities, counts, pinned_labels={"seat_3": ("Assassin",)}
        )
        merlin_tracker = HeterogeneousBeliefTracker(
            public,
            merlin_focal,
            focal_id="seat_0",
            slot_runner=runner,
            group_spaces=(
                GroupSpaceSpec(
                    space_id="projected:adv",
                    space=adv_space,
                    members=frozenset({"seat_3"}),
                    kind="projected",
                    role="adversary_observer",
                ),
            ),
            group_space_mode="all",
        )
        merlin_planner = SpeculativeSignalingPlanner(
            timeline, "seat_0", merlin_tracker, runner
        )
        merlin_result = merlin_planner.evaluate(_make_candidates("seat_0"), step=1)
        m_loud = merlin_result.by_id("loud")
        m_quiet = merlin_result.by_id("quiet")
        assert m_loud.metadata["identification_risk"] > m_quiet.metadata["identification_risk"] + 0.15
        assert m_quiet.continuation_value > m_loud.continuation_value + 0.12
        assert (
            m_loud.frontier_candidate()["domain_features"]["identification_risk"]
            == pytest.approx(m_loud.metadata["identification_risk"])
        )

        # Verify selector renders id_risk into planning prompt text.
        from counterarc.core.llm import LLMClient
        from counterarc.runtime.memory import WorldMemoryAdapter

        selector = FrontierActionSelector(
            memory=WorldMemoryAdapter("seat_0", seat_ids=entities, world=world),
            focal_id="seat_0",
            genome=GEN0_GENOME,
            client=LLMClient(provider="stub"),
            planner=merlin_planner,
            coordinator=None,
            use_llm_for_actions=False,
        )
        rendered = selector._planning_text(merlin_result)
        assert "id_risk=" in rendered

        # 2) Uninformed Servant (seat_1 pinned Servant, no adversary_observer):
        # Drawing Merlin suspicion onto self ("loud") strictly lowers p_id on
        # the true Merlin candidates and therefore INCREASES effective value!
        servant_focal = ConstraintSpace.from_label_counts(
            entities, counts, pinned_labels={"seat_1": ("Servant",)}
        )
        servant_tracker = HeterogeneousBeliefTracker(
            public,
            servant_focal,
            focal_id="seat_1",
            slot_runner=runner,
        )
        servant_planner = SpeculativeSignalingPlanner(
            timeline, "seat_1", servant_tracker, runner
        )
        servant_result = servant_planner.evaluate(_make_candidates("seat_1"), step=1)
        s_loud = servant_result.by_id("loud")
        s_quiet = servant_result.by_id("quiet")
        assert s_loud.metadata["identification_risk"] < s_quiet.metadata["identification_risk"] - 0.05
        assert s_loud.continuation_value > s_quiet.continuation_value + 0.04
    finally:
        world.close()

def test_fragile_survival_does_not_discount_below_baseline() -> None:
    entities = ("seat_0", "seat_1", "seat_2")
    counts = {"Merlin": 1, "Servant": 1, "Assassin": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    focal = ConstraintSpace.from_label_counts(
        entities, counts, pinned_labels={"seat_0": ("Merlin",)}
    )
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    tracker = HeterogeneousBeliefTracker(public, focal, focal_id="seat_0", slot_runner=runner)
    world = World(":memory:")
    timeline = world.timeline("main")
    try:
        planner = SpeculativeSignalingPlanner(timeline, "seat_0", tracker, runner)
        cand = ActionCandidate(
            action_id="neg",
            actor_id="seat_0",
            label="Negative terminal",
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="loss",
                    probability=1.0,
                    terminal=True,
                    terminal_utility=-0.5,
                    leaf=PointLeafSpec(value=-0.5, terminal=True),
                    fragile_survival=FragileRoleSurvivalSpec(
                        target_labels=("Merlin",), weight=1.0, baseline_utility=0.0
                    ),
                ),
            ),
        )
        res = planner.evaluate((cand,), step=1)
        assert res.by_id("neg").continuation_value == pytest.approx(-0.5)
    finally:
        world.close()

def _avalon_5p_relational_c_1(*, role_names: list[str] | None = None, seed: int = 0) -> AvalonEnvPlugin:
    return AvalonEnvPlugin(
        {
            "num_players": 5,
            "quest_leader": 0,
            "role_names": role_names
            or ["Merlin", "Servant", "Servant", "Assassin", "Minion"],
        },
        seed=seed,
    )

def _accuse_op(speaker: str, target: str) -> RelationalClaimOp:
    return RelationalClaimOp(
        speaker_id=speaker,
        target_id=target,
        claim_kind="accuse",
        polarity="deny",
        target_labels=tuple(sorted(EVIL_LABELS)),
        informed_likelihoods={
            "Merlin": (1.25, 0.80),
            "Assassin": (0.85, 1.15),
            "Minion": (0.85, 1.15),
        },
        online_informed_likelihoods={
            "Merlin": (1.10, 0.91),
            "Assassin": (0.92, 1.08),
            "Minion": (0.92, 1.08),
        },
        uninformed_speaker_labels=("Servant",),
        scope="public",
    )

def _tracker_from_seed(
    seed: EpistemicSeed,
    *,
    focal_id: str,
    slot_runner: SandboxedSlotRunner,
) -> HeterogeneousBeliefTracker:
    assert isinstance(seed.public_space, ConstraintSpace)
    assert isinstance(seed.focal_space, ConstraintSpace)
    return HeterogeneousBeliefTracker(
        seed.public_space,
        seed.focal_space,
        focal_id=focal_id,
        slot_runner=slot_runner,
        group_spaces=seed.group_spaces,
        group_space_mode="all",
    )

def test_preview_utterance_persuasion_framing_merlin_shield_and_servant_decoy() -> None:
    assert canonical_genome_hash(GEN0_GENOME).startswith("b0435c9c04a4")
    env = _avalon_5p_relational_c_1()
    stage = env.current_stage()
    assert stage is not None
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    world = World(":memory:")
    timeline = world.timeline("main")
    try:
        # 1) Round 1 Merlin (seat_0): zero public evidence -> accuses Spy leaks
        # private vision (identification_delta > 0), so framer prefers neutral.
        m_seed = env.epistemic_seed("seat_0")
        m_tracker = _tracker_from_seed(m_seed, focal_id="seat_0", slot_runner=runner)
        m_planner = SpeculativeSignalingPlanner(timeline, "seat_0", m_tracker, runner)
        m_framer = CrediblePersuasionFramer(
            timeline, "seat_0", m_planner, m_tracker, runner
        )
        m_goals = env.communication_goals(
            "seat_0", stage, belief_view=m_tracker.belief_view()
        )
        m_brief = m_framer.frame(
            step=1,
            candidates=env.legal_actions("seat_0", stage, belief_view=m_tracker.belief_view()),
            options=m_goals,
        )
        assert m_brief.focal_goal is not None
        assert m_brief.focal_goal.goal_id == "coordinate_team_evidence"
        accuse_goal = next(g for g in m_goals if g.goal_id.startswith("accuse_"))
        assert m_brief.goal_metrics[accuse_goal.goal_id]["identification_delta"] > 0.02
        assert "avoid early unsupported" in m_brief.prompt_fragment.lower()

        # Check public evidence case: once seat_3 is publicly known Evil,
        # Merlin's accusation identification_delta collapses near zero!
        m_tracker.apply_constraint(
            SubsetCountConstraint(
                entities=frozenset({"seat_3"}),
                target_labels=frozenset(EVIL_LABELS),
                min_count=1,
                max_count=1,
                reason="publicly revealed spy",
            ),
            scope="public",
        )
        post_ev_preview = m_tracker.preview_utterance(
            accuse_goal.implied_claims, fragile_labels=("Merlin",)
        )
        assert post_ev_preview.public_plausibility > 0.99
        assert post_ev_preview.identification_delta < 0.005

        # 2) Uninformed Servant (seat_1, no adversary_observer): accusing a
        # publicly suspicious seat draws Merlin posterior onto self, yielding
        # decoy cover (identification_delta <= 0)!
        s_seed = env.epistemic_seed("seat_1")
        s_tracker = _tracker_from_seed(s_seed, focal_id="seat_1", slot_runner=runner)
        s_tracker.apply_constraint(
            SubsetCountConstraint(
                entities=frozenset({"seat_3", "seat_4"}),
                target_labels=frozenset(EVIL_LABELS),
                min_count=2,
                max_count=2,
                reason="late game publicly revealed spies",
            ),
            scope="public",
        )
        s_preview = s_tracker.preview_utterance(
            (_accuse_op("seat_1", "seat_3"),), fragile_labels=("Merlin",)
        )
        assert s_preview.identification_delta <= 0.0

        # 3) Verify discourse_policy.py receives additive preview keys without
        # mutating GEN0_GENOME.
        captured: dict[str, object] = {}

        class _SpyRunner(SandboxedSlotRunner):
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
                if slot_name == "discourse_policy.py" and isinstance(payload, dict):
                    captured.update(payload)
                return super().call(
                    slot_name,
                    function_name,
                    payload,
                    timeout_s=timeout_s,
                    max_steps=max_steps,
                    isolate_process=isolate_process,
                )

        spy_framer = CrediblePersuasionFramer(
            timeline, "seat_0", m_planner, m_tracker, _SpyRunner(GEN0_GENOME.slots)
        )
        spy_framer.frame(
            step=2,
            candidates=env.legal_actions("seat_0", stage, belief_view=m_tracker.belief_view()),
            options=m_goals,
        )
        goals_payload = captured.get("goals")
        assert isinstance(goals_payload, list) and goals_payload
        for key in ("persuasion_utility", "expected_audience_shift", "identification_delta"):
            assert key in goals_payload[0]

        # Test explicit GoalOption with high focal utility still flips when
        # exposure delta is high.
        forced_options = (
            GoalOption(
                goal_id="loud_accuse",
                description="Accuse seat_3 loudly.",
                public_plausibility=0.45,
                focal_utility=0.95,
                implied_claims=(_accuse_op("seat_0", "seat_3"),),
                fragile_labels=("Merlin",),
            ),
            GoalOption(
                goal_id="neutral_public",
                description="Stick to public facts.",
                public_plausibility=0.65,
                focal_utility=0.65,
                implied_claims=(),
                fragile_labels=("Merlin",),
            ),
        )
        fresh_m_tracker = _tracker_from_seed(m_seed, focal_id="seat_0", slot_runner=runner)
        fresh_planner = SpeculativeSignalingPlanner(
            timeline, "seat_0", fresh_m_tracker, runner
        )
        fresh_framer = CrediblePersuasionFramer(
            timeline, "seat_0", fresh_planner, fresh_m_tracker, runner
        )
        res_brief = fresh_framer.frame(
            step=1,
            candidates=env.legal_actions("seat_0", stage, belief_view=fresh_m_tracker.belief_view()),
            options=forced_options,
        )
        assert res_brief.focal_goal is not None
        assert res_brief.focal_goal.goal_id == "neutral_public"
    finally:
        world.close()

def test_identification_risk_normalizes_multi_seat_labels() -> None:
    """Normalized identification_risk avoids saturating at 1.0 for multi-seat sets."""
    entities = ("p0", "p1", "p2", "p3")
    counts = {"ally": 2, "rival": 2}
    focal = ConstraintSpace.from_label_counts(
        entities, counts, pinned_labels={"p0": ("ally",), "p1": ("ally",)}
    )
    uniform_obs = ConstraintSpace.from_label_counts(entities, counts)
    # Without normalization, sum_e P_focal(e in ally) * P_obs(e in ally) = 1*0.5 + 1*0.5 = 1.0.
    # With normalization by max(1.0, sum P_focal) = 2.0, exact risk is 0.5.
    assert identification_risk(focal, [uniform_obs], ("ally",)) == pytest.approx(0.5)
    assert identification_risk(focal, [focal], ("ally",)) == pytest.approx(1.0)
