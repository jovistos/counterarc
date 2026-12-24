"""Tests for Phase 3 (RelationalClaimOp, echo discounting, text-grounded
extraction, and zero-LLM preview_utterance in CrediblePersuasionFramer)."""

from __future__ import annotations

import math

import pytest
from canonarc import World
from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.archive.rung0_gate import canonical_genome_hash
from counterarc.cli import build_parser
from counterarc.core.channels import TurnDecision, UtteranceSubmission
from counterarc.core.epistemic_ir import (
    GoalOption,
    ObservationEvent,
    RelationalClaimOp,
)
from counterarc.core.genome_schema import GEN0_GENOME
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.plugins.avalon.plugin import EVIL_LABELS, GOOD_LABELS, AvalonEnvPlugin
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.belief_tracker import HeterogeneousBeliefTracker
from counterarc.runtime.memory import CommitmentParser
from counterarc.runtime.persuasion import CrediblePersuasionFramer
from counterarc.runtime.planner import SpeculativeSignalingPlanner


def _avalon_5p(*, role_names: list[str] | None = None, seed: int = 0) -> AvalonEnvPlugin:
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


def _log_odds(p: float) -> float:
    p = max(1e-9, min(1.0 - 1e-9, float(p)))
    return math.log(p / (1.0 - p))


def test_relational_claim_schema_round_trip() -> None:
    op = _accuse_op("seat_0", "seat_3")
    event = ObservationEvent(
        event_id="speech_1",
        step=1,
        kind="public_speech",
        actor_id="seat_0",
        scope="public",
        utterance_text="I accuse seat_3.",
        epistemic_ops=(op,),
    )
    dumped = event.model_dump()
    restored = ObservationEvent.model_validate(dumped)
    assert len(restored.epistemic_ops) == 1
    assert isinstance(restored.epistemic_ops[0], RelationalClaimOp)
    assert restored.epistemic_ops[0] == op


def test_relational_claim_informed_exposure_and_zero_leak() -> None:
    env = _avalon_5p()
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    trackers = {}
    for seat in ("seat_0", "seat_1", "seat_3"):
        seed = env.epistemic_seed(seat)
        trackers[seat] = HeterogeneousBeliefTracker(
            seed.public_space,
            seed.focal_space,
            focal_id=seat,
            slot_runner=runner,
            group_spaces=seed.group_spaces,
            group_space_mode="all",
        )
    merlin_t = trackers["seat_0"]
    before_adv_m = merlin_t.posterior("projected:informed_evil")["seat_0"]["Merlin"]
    before_pub_m = merlin_t.posterior("public")["seat_0"]["Merlin"]
    before_pub_e = sum(
        merlin_t.posterior("public")["seat_3"].get(lbl, 0.0) for lbl in EVIL_LABELS
    )

    op = _accuse_op("seat_0", "seat_3")
    for tracker in trackers.values():
        assert tracker.apply_op(op, event_scope="public")

    after_adv_m = merlin_t.posterior("projected:informed_evil")["seat_0"]["Merlin"]
    after_pub_m = merlin_t.posterior("public")["seat_0"]["Merlin"]
    after_pub_e = sum(
        merlin_t.posterior("public")["seat_3"].get(lbl, 0.0) for lbl in EVIL_LABELS
    )
    # In Assassin's space (seat_3 pinned Evil), accusing seat_3 exposes Merlin
    # more than in the unpinned public space (attenuated online by novelty and
    # conservative listener ratios).
    assert (after_adv_m - before_adv_m) > 0.01
    assert (after_adv_m - before_adv_m) > abs(after_pub_m - before_pub_m) + 0.008
    # Cheap-talk nudge on target stays mild (never collapses posteriors).
    assert abs(after_pub_e - before_pub_e) < 0.08

    # Zero-leak: public_space must stay identical across Merlin, Servant, Assassin.
    p_m = trackers["seat_0"].public_space.marginals()
    p_s = trackers["seat_1"].public_space.marginals()
    p_a = trackers["seat_3"].public_space.marginals()
    for seat in env.participants():
        for lbl in p_m[seat]:
            assert p_m[seat][lbl] == pytest.approx(p_s[seat][lbl], abs=1e-12)
            assert p_m[seat][lbl] == pytest.approx(p_a[seat][lbl], abs=1e-12)


def test_uninformed_only_claim_does_not_hallucinate_evidence() -> None:
    entities = ("seat_0", "seat_1", "seat_2", "seat_3", "seat_4")
    counts = {"Merlin": 1, "Servant": 2, "Assassin": 1, "Minion": 1}
    space = ConstraintSpace.from_label_counts(entities, counts)
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    tracker = HeterogeneousBeliefTracker(
        space, space.copy(), focal_id="seat_1", slot_runner=runner
    )
    before = tracker.posterior("public")
    op = RelationalClaimOp(
        speaker_id="seat_0",
        target_id="seat_3",
        claim_kind="accuse",
        polarity="deny",
        target_labels=("Assassin", "Minion"),
        informed_likelihoods={},
        uninformed_speaker_labels=("Merlin", "Servant", "Assassin", "Minion"),
        scope="public",
    )
    assert tracker.apply_op(op, event_scope="public")
    after = tracker.posterior("public")
    for seat in entities:
        for lbl in before[seat]:
            assert after[seat][lbl] == pytest.approx(before[seat][lbl], abs=1e-12)


def test_echo_discounting_breach_attenuation_and_hard_evidence_reset() -> None:
    env = _avalon_5p()
    seed = env.epistemic_seed("seat_0")
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    tracker = HeterogeneousBeliefTracker(
        seed.public_space,
        seed.focal_space,
        focal_id="seat_0",
        slot_runner=runner,
        group_spaces=seed.group_spaces,
        group_space_mode="all",
    )
    adv_id = "projected:informed_evil"

    # 1) Self repeat (k_self=1, k_echo=1 -> weight = 0.25 * 0.50 = 0.125).
    p0 = tracker.posterior(adv_id)["seat_0"]["Merlin"]
    tracker.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    p1 = tracker.posterior(adv_id)["seat_0"]["Merlin"]
    tracker.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    p2 = tracker.posterior(adv_id)["seat_0"]["Merlin"]
    delta1 = _log_odds(p1) - _log_odds(p0)
    delta2 = _log_odds(p2) - _log_odds(p1)
    assert delta1 > 0.0
    assert delta2 > 0.0
    assert delta2 == pytest.approx(0.125 * delta1, rel=0.05)

    # 2) Table bandwagon by a DIFFERENT speaker (k_self=0, k_echo=1 -> weight = 0.50).
    fresh_t = HeterogeneousBeliefTracker(
        seed.public_space,
        seed.focal_space,
        focal_id="seat_0",
        slot_runner=runner,
        group_spaces=seed.group_spaces,
        group_space_mode="all",
    )
    q0 = fresh_t.posterior(adv_id)["seat_0"]["Merlin"]
    fresh_t.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    d_first = _log_odds(fresh_t.posterior(adv_id)["seat_0"]["Merlin"]) - _log_odds(q0)
    q_before_s1 = fresh_t.posterior(adv_id)["seat_1"]["Merlin"]
    fresh_t.apply_op(_accuse_op("seat_1", "seat_3"), event_scope="public")
    q_after_s1 = fresh_t.posterior(adv_id)["seat_1"]["Merlin"]
    d_echo = _log_odds(q_after_s1) - _log_odds(q_before_s1)
    assert d_echo > 0.0
    assert d_echo == pytest.approx(0.50 * d_first, rel=0.08)

    # 3) Private constraint decays focal table_target_counts ONLY while
    # preserving speaker_target_counts, leaving public_claim_ledger intact.
    tracker.apply_constraint(
        SubsetCountConstraint(
            entities=frozenset({"seat_3", "seat_4"}),
            target_labels=frozenset(EVIL_LABELS),
            min_count=1,
            reason="private test constraint",
        ),
        scope="chain",
    )
    assert tracker._focal_claim_ledger.counts("seat_0", "seat_3", "deny") == (2, 1)
    assert tracker._public_claim_ledger.counts("seat_0", "seat_3", "deny") == (2, 2)

    # 4) Public constraint decays public table_target_counts while preserving
    # speaker_target_counts so repeat speakers remain saturated across quests.
    tracker.apply_constraint(
        SubsetCountConstraint(
            entities=frozenset({"seat_1", "seat_3"}),
            target_labels=frozenset(EVIL_LABELS),
            min_count=1,
            reason="public quest outcome",
        ),
        scope="public",
    )
    assert tracker._public_claim_ledger.counts("seat_0", "seat_3", "deny") == (2, 1)

    # 5) Breach rate attenuates speaker's claim weight.
    clean_t = HeterogeneousBeliefTracker(
        seed.public_space,
        seed.focal_space,
        focal_id="seat_0",
        slot_runner=runner,
        group_spaces=seed.group_spaces,
        group_space_mode="all",
    )
    breach_t = clean_t.fork()
    breach_t.record_breach("seat_0")
    before_c = clean_t.posterior(adv_id)["seat_0"]["Merlin"]
    before_b = breach_t.posterior(adv_id)["seat_0"]["Merlin"]
    clean_t.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    breach_t.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    assert (breach_t.posterior(adv_id)["seat_0"]["Merlin"] - before_b) == pytest.approx(
        0.0, abs=1e-12
    )
    assert (clean_t.posterior(adv_id)["seat_0"]["Merlin"] - before_c) > 0.01


def test_fork_snapshot_isolation_and_kill_switch() -> None:
    env = _avalon_5p()
    seed = env.epistemic_seed("seat_0")
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    tracker = HeterogeneousBeliefTracker(
        seed.public_space,
        seed.focal_space,
        focal_id="seat_0",
        slot_runner=runner,
        group_spaces=seed.group_spaces,
        group_space_mode="all",
    )
    snap = tracker.snapshot()
    forked = tracker.fork()
    forked.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    assert tracker._public_claim_ledger.counts("seat_0", "seat_3", "deny") == (0, 0)
    assert forked._public_claim_ledger.counts("seat_0", "seat_3", "deny") == (1, 1)

    tracker.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    assert tracker._public_claim_ledger.counts("seat_0", "seat_3", "deny") == (1, 1)
    tracker.restore(snap)
    assert tracker._public_claim_ledger.counts("seat_0", "seat_3", "deny") == (0, 0)

    # Kill-switch disables listener updates while preserving preview_utterance.
    parser = build_parser()
    args = parser.parse_args(["crossplay", "--env", "avalon", "--disable-claim-updates"])
    assert args.disable_claim_updates is True
    off_agent = CounterArcAgent(
        "seat_0",
        seat_ids=env.participants(),
        enable_claim_updates=False,
    )
    off_agent.initialize_epistemics(seed)
    assert off_agent.belief_tracker is not None
    before_pub = off_agent.belief_tracker.posterior("public")
    assert not off_agent.belief_tracker.apply_op(_accuse_op("seat_0", "seat_3"), event_scope="public")
    assert off_agent.belief_tracker.posterior("public") == before_pub
    preview = off_agent.belief_tracker.preview_utterance(
        (_accuse_op("seat_0", "seat_3"),), fragile_labels=("Merlin",)
    )
    assert preview.identification_delta > 0.0
    assert off_agent.belief_tracker.posterior("public") == before_pub


def test_text_grounded_claim_extraction_and_negation_safety() -> None:
    entities = ("seat_0", "seat_1", "seat_2", "seat_3", "seat_4")
    # Negation must not emit a false accusation.
    assert CommitmentParser.extract_stances(
        "I do not accuse seat_2.", actor_id="seat_0", entities=entities
    ) == (("vouch", "affirm", "seat_2"),)
    # Self-targeting is ignored.
    assert (
        CommitmentParser.extract_stances(
            "I trust seat_0.", actor_id="seat_0", entities=entities
        )
        == ()
    )
    # Multiple clauses extracted cleanly.
    stances = CommitmentParser.extract_stances(
        "I accuse seat_3, but I vouch for seat_1.",
        actor_id="seat_0",
        entities=entities,
    )
    assert ("accuse", "deny", "seat_3") in stances
    assert ("vouch", "affirm", "seat_1") in stances

    # End-to-end through AvalonEnvPlugin._apply_discussion with zero role leak.
    env_a = _avalon_5p(role_names=["Merlin", "Servant", "Servant", "Assassin", "Minion"])
    env_b = _avalon_5p(role_names=["Servant", "Merlin", "Servant", "Assassin", "Minion"])
    stage_a = env_a.current_stage()
    stage_b = env_b.current_stage()
    assert stage_a is not None and stage_b is not None
    utterance = "I suspect Player 3 and vouch for seat_1."
    ev_a = env_a.apply(
        (
            TurnDecision(
                stage_id=stage_a.stage_id,
                actor_id="seat_0",
                action_id="speak",
                utterance=UtteranceSubmission(channel_id="discussion", text=utterance),
            ),
        )
    )
    ev_b = env_b.apply(
        (
            TurnDecision(
                stage_id=stage_b.stage_id,
                actor_id="seat_0",
                action_id="speak",
                utterance=UtteranceSubmission(channel_id="discussion", text=utterance),
            ),
        )
    )
    assert ev_a[0].epistemic_ops == ev_b[0].epistemic_ops
    assert len(ev_a[0].epistemic_ops) == 2
    by_target = {op.target_id: op for op in ev_a[0].epistemic_ops if isinstance(op, RelationalClaimOp)}
    assert by_target["seat_3"].claim_kind == "accuse"
    assert by_target["seat_3"].target_labels == tuple(sorted(EVIL_LABELS))
    assert by_target["seat_1"].claim_kind == "vouch"
    assert by_target["seat_1"].target_labels == tuple(sorted(GOOD_LABELS))

    # Neutral statement emits zero claim ops.
    stage_next = env_a.current_stage()
    assert stage_next is not None
    ev_neutral = env_a.apply(
        (
            TurnDecision(
                stage_id=stage_next.stage_id,
                actor_id=stage_next.actor_ids[0],
                action_id="speak",
                utterance=UtteranceSubmission(
                    channel_id="discussion",
                    text="Let us review the public voting record.",
                ),
            ),
        )
    )
    assert ev_neutral[0].epistemic_ops == ()


def test_preview_utterance_persuasion_framing_merlin_shield_and_servant_decoy() -> None:
    assert canonical_genome_hash(GEN0_GENOME).startswith("b0435c9c04a4")
    env = _avalon_5p()
    stage = env.current_stage()
    assert stage is not None
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    world = World(":memory:")
    timeline = world.timeline("main")
    try:
        # 1) Round 1 Merlin (seat_0): zero public evidence -> accuses Spy leaks
        # private vision (identification_delta > 0), so framer prefers neutral.
        m_seed = env.epistemic_seed("seat_0")
        m_tracker = HeterogeneousBeliefTracker(
            m_seed.public_space,
            m_seed.focal_space,
            focal_id="seat_0",
            slot_runner=runner,
            group_spaces=m_seed.group_spaces,
            group_space_mode="all",
        )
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
        s_tracker = HeterogeneousBeliefTracker(
            s_seed.public_space,
            s_seed.focal_space,
            focal_id="seat_1",
            slot_runner=runner,
            group_spaces=s_seed.group_spaces,
            group_space_mode="all",
        )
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

        class _SpyRunner:
            def call(self, slot_name: str, fn_name: str, payload: dict[str, object]) -> dict[str, object]:
                if slot_name == "discourse_policy.py":
                    captured.update(payload)
                return runner.call(slot_name, fn_name, payload)

        spy_framer = CrediblePersuasionFramer(
            timeline, "seat_0", m_planner, m_tracker, _SpyRunner()  # type: ignore[arg-type]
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
        fresh_m_tracker = HeterogeneousBeliefTracker(
            m_seed.public_space,
            m_seed.focal_space,
            focal_id="seat_0",
            slot_runner=runner,
            group_spaces=m_seed.group_spaces,
            group_space_mode="all",
        )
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


def test_spy_communication_goals_frame_good_and_never_bus_unburned_partner() -> None:
    env = _avalon_5p()
    stage = env.current_stage()
    assert stage is not None
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    spy_seed = env.epistemic_seed("seat_3")  # Assassin, partner is seat_4 (Minion)
    tracker = HeterogeneousBeliefTracker(
        spy_seed.public_space,
        spy_seed.focal_space,
        focal_id="seat_3",
        slot_runner=runner,
        group_spaces=spy_seed.group_spaces,
        group_space_mode="all",
    )
    # Publicly suspect {seat_1, seat_3} after a failed quest so seat_1 is the
    # most scapegoatable Good seat (4/7) and partner seat_4 is unburned (5/7 Good).
    tracker.apply_constraint(
        SubsetCountConstraint(
            entities=frozenset({"seat_1", "seat_3"}),
            target_labels=frozenset(EVIL_LABELS),
            min_count=1,
            reason="failed quest containing seat_1 and seat_3",
        ),
        scope="public",
    )
    goals = env.communication_goals(
        "seat_3", stage, belief_view=tracker.belief_view()
    )
    assert goals
    for goal in goals:
        assert goal.fragile_labels == tuple(sorted(EVIL_LABELS))
        assert not goal.goal_id.startswith("accuse_seat_4")
    goal_ids = {g.goal_id for g in goals}
    assert "accuse_seat_1" in goal_ids
    assert "vouch_seat_4" in goal_ids

    frame_good_op = env._build_relational_claim(
        speaker_id="seat_3",
        target_id="seat_1",
        claim_kind="accuse",
        polarity="deny",
    )
    bus_partner_op = env._build_relational_claim(
        speaker_id="seat_3",
        target_id="seat_4",
        claim_kind="accuse",
        polarity="deny",
    )
    frame_preview = tracker.preview_utterance(
        (frame_good_op,), fragile_labels=tuple(sorted(EVIL_LABELS))
    )
    bus_preview = tracker.preview_utterance(
        (bus_partner_op,), fragile_labels=tuple(sorted(EVIL_LABELS))
    )
    # Framing a publicly suspicious Good seat induces strictly less coalition
    # exposure and higher plausibility than bussing an unburned Spy partner.
    assert frame_preview.identification_delta < bus_preview.identification_delta
    assert frame_preview.public_plausibility > bus_preview.public_plausibility

    w_plaus = 0.55
    observer_penalty = 1.5
    frame_score = (
        w_plaus * frame_preview.public_plausibility
        + (1.0 - w_plaus) * frame_preview.audience_alignment_delta
        - observer_penalty * frame_preview.identification_delta
    )
    bus_score = (
        w_plaus * bus_preview.public_plausibility
        + (1.0 - w_plaus) * bus_preview.audience_alignment_delta
        - observer_penalty * bus_preview.identification_delta
    )
    assert frame_score > bus_score

    # Verify audience_alignment_delta measures claim-target persuasion shift.
    pre_target = tracker.public_space.prob_subset_count(
        ("seat_1",), tuple(sorted(EVIL_LABELS)), min_count=1
    )
    forked = tracker.fork()
    forked.apply_relational_claim(frame_good_op, is_preview=True)
    post_target = forked.public_space.prob_subset_count(
        ("seat_1",), tuple(sorted(EVIL_LABELS)), min_count=1
    )
    assert frame_preview.audience_alignment_delta == pytest.approx(
        post_target - pre_target, abs=1e-9
    )


def test_post_quest_public_obvious_claim_novelty_attenuation() -> None:
    env = _avalon_5p()
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    adv_id = "projected:informed_evil"

    # 1) speaker_target_counts persists across public quest likelihoods.
    seed = env.epistemic_seed("seat_0")
    persist_t = HeterogeneousBeliefTracker(
        seed.public_space,
        seed.focal_space,
        focal_id="seat_0",
        slot_runner=runner,
        group_spaces=seed.group_spaces,
        group_space_mode="all",
    )
    pre_op = env._build_relational_claim(
        speaker_id="seat_1",
        target_id="seat_3",
        claim_kind="accuse",
        polarity="deny",
    )
    assert persist_t.apply_op(pre_op, event_scope="public")
    assert persist_t._public_claim_ledger.counts("seat_1", "seat_3", "deny") == (1, 1)
    assert persist_t.apply_subset_likelihood(
        ("seat_0", "seat_1", "seat_2"),
        tuple(sorted(EVIL_LABELS)),
        observed_count=0,
        event_rate=0.95,
        scope="public",
    )
    k_self, k_echo = persist_t._public_claim_ledger.counts("seat_1", "seat_3", "deny")
    assert k_self == 1
    assert k_echo == 0

    # 2) On a fresh post-quest tracker where P_public(seat_3 in Evil) > 0.85,
    # an uninformed Servant accusing seat_3 causes < 0.005 spurious Merlin shift.
    fresh_t = HeterogeneousBeliefTracker(
        seed.public_space,
        seed.focal_space,
        focal_id="seat_0",
        slot_runner=runner,
        group_spaces=seed.group_spaces,
        group_space_mode="all",
    )
    assert fresh_t.apply_subset_likelihood(
        ("seat_0", "seat_1", "seat_2"),
        tuple(sorted(EVIL_LABELS)),
        observed_count=0,
        event_rate=0.95,
        scope="public",
    )
    p_pub_evil_3 = fresh_t.public_space.prob_subset_count(
        ("seat_3",), tuple(sorted(EVIL_LABELS)), min_count=1
    )
    assert 0.85 < p_pub_evil_3 < 1.0
    before_adv_m = fresh_t.posterior(adv_id)["seat_1"]["Merlin"]
    before_pub_m = fresh_t.posterior("public")["seat_1"]["Merlin"]
    assert fresh_t.apply_op(pre_op, event_scope="public")
    after_adv_m = fresh_t.posterior(adv_id)["seat_1"]["Merlin"]
    after_pub_m = fresh_t.posterior("public")["seat_1"]["Merlin"]
    assert abs(after_adv_m - before_adv_m) < 0.005
    assert abs(after_pub_m - before_pub_m) < 0.005
