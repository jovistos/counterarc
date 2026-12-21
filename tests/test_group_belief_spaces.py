from __future__ import annotations

import json
from pathlib import Path

import pytest
from canonarc import World
from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.cli import main as cli_main
from counterarc.core.match import drive_match
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.core.types import ActionCandidate
from counterarc.plugins.avalon.plugin import AvalonEnvPlugin
from counterarc.plugins.avalon.presets import generate_presets as generate_avalon_presets
from counterarc.plugins.decrypto.plugin import DecryptoEnvPlugin
from counterarc.plugins.decrypto.presets import generate_presets as generate_decrypto_presets
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.belief_tracker import (
    ActionObservation,
    GroupSpaceSpec,
    HeterogeneousBeliefTracker,
)
from counterarc.runtime.genome import GEN0_GENOME
from counterarc.runtime.persuasion import CrediblePersuasionFramer, GoalOption
from counterarc.runtime.speculative_planner import SpeculativeSignalingPlanner


def test_group_space_mode_off_is_bit_for_bit_identical() -> None:
    preset = generate_avalon_presets(1, variant="5p_standard", seed=7)[0]
    plugin_base = AvalonEnvPlugin(preset, seed=7)
    plugin_off = AvalonEnvPlugin(preset, seed=7)

    agents_base = {
        seat: CounterArcAgent(
            seat,
            seat_ids=plugin_base.participants(),
            fact_predicates=plugin_base.fact_predicates,
            public_space=plugin_base.public_space,
            focal_space=plugin_base.focal_space(seat),
        )
        for seat in plugin_base.participants()
    }
    agents_off = {
        seat: CounterArcAgent(
            seat,
            seat_ids=plugin_off.participants(),
            fact_predicates=plugin_off.fact_predicates,
            public_space=plugin_off.public_space,
            focal_space=plugin_off.focal_space(seat),
            group_spaces=plugin_off.group_space_specs(seat),
            group_space_mode="off",
        )
        for seat in plugin_off.participants()
    }
    for seat, agent in agents_off.items():
        assert agent.belief_tracker is not None
        assert agent.belief_tracker.group_spaces == {}
        assert set(agent.belief_tracker.entropies()) == {"public", "focal"}
        assert (
            agent.belief_tracker.posterior("focal")
            == agents_base[seat].belief_tracker.posterior("focal")  # type: ignore[union-attr]
        )

    rec_base = drive_match(plugin_base, agents_base)
    rec_off = drive_match(plugin_off, agents_off)
    assert rec_off.winner_side == rec_base.winner_side
    assert rec_off.transcript == rec_base.transcript
    assert rec_off.public_events == rec_base.public_events


def test_common_knowledge_symmetry_with_isolated_actor_weights_in_7p_mordred() -> None:
    preset = generate_avalon_presets(1, variant="7p_mordred", seed=3)[0]
    plugin = AvalonEnvPlugin(preset, seed=3)
    roles = plugin.seat_roles()
    evil_seats = [
        seat for seat, side in plugin.seat_factions().items() if side == "evil"
    ]
    assert len(evil_seats) == 3

    # Even if an evolved belief_features.py branches on focal_id, group spaces
    # pass space_id as focal_id and keep per-space seen_actions + actor_states,
    # guaranteeing exact bit-for-bit common knowledge across all group members.
    asymmetric_genome = GEN0_GENOME.with_slot(
        "belief_features.py",
        """def extract_belief_features(payload):
    boost = 1.8 if payload.get("focal_id") == payload.get("actor_id") else 1.0
    seen = (payload.get("context") or {}).get("seen_actions") or []
    damp = 0.6 if payload.get("action") in seen else 1.0
    return {"public_weight": boost * damp, "strategic_weight": boost * damp}
""",
    )
    evil_agents = {
        seat: CounterArcAgent(
            seat,
            genome=asymmetric_genome,
            seat_ids=plugin.participants(),
            fact_predicates=plugin.fact_predicates,
            public_space=plugin.public_space,
            focal_space=plugin.focal_space(seat),
            group_spaces=plugin.group_space_specs(seat),
            group_space_mode="own",
        )
        for seat in evil_seats
    }
    for seat, agent in evil_agents.items():
        assert agent.belief_tracker is not None
        assert "group:informed_evil" in agent.belief_tracker.group_spaces
        # Own specific Evil card is 1.0 in focal_space, 1/3 in group_space.
        own_role = roles[seat]
        assert agent.belief_tracker.posterior("focal")[seat][own_role] == pytest.approx(1.0)
        assert agent.belief_tracker.posterior("group:informed_evil")[seat][
            own_role
        ] == pytest.approx(1.0 / 3.0)

    # Give only the first Evil seat a private chain update (e.g., private intuition)
    # and give all Evil seats public + group updates.
    first_evil = evil_seats[0]
    first_tracker = evil_agents[first_evil].belief_tracker
    assert first_tracker is not None
    first_tracker.observe(
        ActionObservation(
            actor_id=evil_seats[1],
            action="private_tell",
            legal_actions=("private_tell", "noop"),
            public_label_likelihoods={"Morgana": 0.9, "Assassin": 0.1, "Mordred": 0.1},
            public=False,
        )
    )

    good_actor = next(
        seat for seat, side in plugin.seat_factions().items() if side == "good"
    )
    pub_obs = ActionObservation(
        actor_id=good_actor,
        action="reject",
        legal_actions=("approve", "reject"),
        public_label_likelihoods={"Merlin": 0.85, "Percival": 0.45, "Servant": 0.20},
        strategic_label_likelihoods={"Merlin": 0.92, "Percival": 0.40, "Servant": 0.15},
        approval=False,
        public=True,
    )
    grp_obs = ActionObservation(
        actor_id=evil_seats[0],
        action="group_signal",
        legal_actions=("group_signal", "pass"),
        public_label_likelihoods={"Mordred": 0.85, "Morgana": 0.25, "Assassin": 0.20},
        public=False,
        group_members=tuple(evil_seats),
    )
    constraint = SubsetCountConstraint(
        entities=frozenset({good_actor, evil_seats[0]}),
        target_labels=frozenset({"Assassin", "Morgana", "Mordred"}),
        min_count=1,
        reason="failed 2-seat quest",
    )

    for agent in evil_agents.values():
        tracker = agent.belief_tracker
        assert tracker is not None
        tracker.observe(pub_obs)
        tracker.observe(grp_obs)
        tracker.apply_constraint(constraint, scope="public")

    ref_tracker = evil_agents[evil_seats[0]].belief_tracker
    assert ref_tracker is not None
    ref_group_post = ref_tracker.posterior("group:informed_evil")
    ref_group_states = ref_tracker.group_actor_states("group:informed_evil")
    for other_seat in evil_seats[1:]:
        other_tracker = evil_agents[other_seat].belief_tracker
        assert other_tracker is not None
        # Focal posteriors differ because each seat pins its own card + chain tell.
        assert other_tracker.posterior("focal") != ref_tracker.posterior("focal")
        # Group posteriors and isolated actor mixture weights stay bit-for-bit equal!
        assert other_tracker.posterior("group:informed_evil") == ref_group_post
        assert other_tracker.group_actor_states("group:informed_evil") == ref_group_states


def test_partial_cloak_gate_blocks_projected_space_in_7p_mordred_and_7p_oberon() -> None:
    for variant, expect_projected in (
        ("5p_standard", True),
        ("6p_percival_morgana", True),
        ("7p_mordred", False),
        ("7p_oberon", False),
    ):
        preset = generate_avalon_presets(1, variant=variant, seed=11)[0]
        plugin = AvalonEnvPlugin(preset, seed=11)
        merlin_seat = next(
            seat for seat, role in plugin.seat_roles().items() if role == "Merlin"
        )
        specs = plugin.group_space_specs(merlin_seat)
        if expect_projected:
            assert len(specs) == 1
            assert specs[0]["space_id"] == "projected:informed_evil"
            assert specs[0]["kind"] == "projected"
            assert specs[0]["role"] == "adversary_observer"

            # Mode 'own' ignores projected spaces; mode 'all' activates them.
            agent_own = CounterArcAgent(
                merlin_seat,
                seat_ids=plugin.participants(),
                public_space=plugin.public_space,
                focal_space=plugin.focal_space(merlin_seat),
                group_spaces=specs,
                group_space_mode="own",
            )
            agent_all = CounterArcAgent(
                merlin_seat,
                seat_ids=plugin.participants(),
                public_space=plugin.public_space,
                focal_space=plugin.focal_space(merlin_seat),
                group_spaces=specs,
                group_space_mode="all",
            )
            assert agent_own.belief_tracker is not None
            assert agent_all.belief_tracker is not None
            assert agent_own.belief_tracker.group_spaces == {}
            assert "projected:informed_evil" in agent_all.belief_tracker.group_spaces
            # Prompt posterior block still prints only public & focal tables (no bloat).
            posterior_prompt = agent_all._posterior_text()
            assert "projected:informed_evil" not in posterior_prompt
            assert "  public " in posterior_prompt
            assert "  focal " in posterior_prompt
        else:
            assert specs == ()


def test_adversary_observer_convex_exposure_blending_for_seer() -> None:
    # 4 seats: 1 seer, 1 loyalist, 2 saboteurs (saboteurs at seat_2, seat_3).
    # In public_space, P(seat_0 = seer) = 0.25.
    # In projected adversary space (which already knows seat_2 & seat_3 are saboteurs),
    # P(seat_0 = seer) = 0.50! An action with strong seer vs loyalist separation
    # shifts P(seat_0 = seer) much more sharply inside the adversary space.
    entities = ("seat_0", "seat_1", "seat_2", "seat_3")
    counts = {"seer": 1, "loyal": 1, "saboteur": 2}
    public = ConstraintSpace.from_label_counts(entities, counts)
    focal = ConstraintSpace.from_label_counts(
        entities,
        counts,
        pinned_labels={
            "seat_0": ("seer",),
            "seat_1": ("loyal",),
            "seat_2": ("saboteur",),
            "seat_3": ("saboteur",),
        },
    )
    adversary = ConstraintSpace.from_label_counts(
        entities,
        counts,
        pinned_labels={
            "seat_0": ("seer", "loyal"),
            "seat_1": ("seer", "loyal"),
            "seat_2": ("saboteur",),
            "seat_3": ("saboteur",),
        },
    )
    adv_spec = GroupSpaceSpec(
        space_id="projected:saboteurs",
        space=adversary,
        members=frozenset({"seat_2", "seat_3"}),
        kind="projected",
        role="adversary_observer",
        blend_weight=0.5,
    )
    runner = SandboxedSlotRunner(GEN0_GENOME.slots)
    tracker_off = HeterogeneousBeliefTracker(
        public, focal, focal_id="seat_0", slot_runner=runner, group_spaces=(adv_spec,), group_space_mode="off"
    )
    tracker_all = HeterogeneousBeliefTracker(
        public, focal, focal_id="seat_0", slot_runner=runner, group_spaces=(adv_spec,), group_space_mode="all"
    )

    # Action likelihoods: saboteur & seer both play 'flag' often (0.90), while
    # uninformed loyalist rarely plays 'flag' (0.10). To the public table, 'flag'
    # could easily be a saboteur OR a seer, muting P_pub(seat_0=seer) growth;
    # to the saboteurs (who know seat_0 is NOT a saboteur!), 'flag' singles out seat_0 as seer!
    candidate = ActionCandidate(
        action_id="flag",
        actor_id="seat_0",
        label="Flag tainted roster",
        public_observation={
            "summary": "seat_0 flags tainted roster.",
            "public_label_likelihoods": {"seer": 0.90, "loyal": 0.10, "saboteur": 0.90},
            "strategic_label_likelihoods": {"seer": 0.90, "loyal": 0.10, "saboteur": 0.90},
            "exposure_labels": ["seer"],
        },
        metadata={"exposure_labels": ["seer"]},
    )
    world = World(":memory:")
    timeline = world.timeline("main")
    planner_off = SpeculativeSignalingPlanner(
        timeline, "seat_0", tracker_off, runner, simulate_timeline=False
    )
    planner_all = SpeculativeSignalingPlanner(
        timeline, "seat_0", tracker_all, runner, simulate_timeline=False
    )
    res_off = planner_off.evaluate([candidate], step=1, legal_actions=("flag", "pass"))
    res_all = planner_all.evaluate([candidate], step=1, legal_actions=("flag", "pass"))

    plan_off = res_off.by_id("flag")
    plan_all = res_all.by_id("flag")
    assert plan_all.metadata["adversary_exposure"] > plan_all.metadata["raw_public_exposure"]
    assert plan_all.public_exposure == pytest.approx(
        0.5 * plan_all.metadata["raw_public_exposure"]
        + 0.5 * plan_all.metadata["adversary_exposure"]
    )
    assert plan_all.public_exposure > plan_off.public_exposure


def test_decrypto_group_space_updates_team_without_leaking_to_interceptor() -> None:
    preset_a = generate_decrypto_presets(1, variant="short_4t", seed=9)[0]
    preset_b = dict(preset_a)
    preset_b["keywords"] = ["VOLCANO", "LIBRARY", "PENGUIN", "SATELLITE"]

    def _run_with_fixed_clues(preset: dict) -> tuple[DecryptoEnvPlugin, dict[str, CounterArcAgent]]:
        plugin = DecryptoEnvPlugin(preset, group_space_mode="all")
        agents = {
            seat: CounterArcAgent(
                seat,
                seat_ids=plugin.participants(),
                fact_predicates=plugin.fact_predicates,
                public_space=plugin.public_space,
                focal_space=plugin.focal_space(seat),
                group_spaces=plugin.group_space_specs(seat),
                group_space_mode="all",
            )
            for seat in plugin.participants()
        }
        stage = plugin.current_stage()
        assert stage is not None
        from counterarc.core.types import TurnDecision

        events = plugin.apply(
            [
                TurnDecision(
                    actor_id="encoder",
                    stage_id=stage.stage_id,
                    action_id="speak",
                    public_text="My clues are magma, shelf, and orbit.",
                    metadata={"hints": ["magma", "shelf", "orbit"]},
                )
            ]
        )
        from counterarc.core.match import observations_for_seat

        for seat, agent in agents.items():
            agent.observe(observations_for_seat(events, seat))
        return plugin, agents

    _plugin_a, agents_a = _run_with_fixed_clues(preset_a)
    _plugin_b, agents_b = _run_with_fixed_clues(preset_b)

    enc_a = agents_a["encoder"].belief_tracker
    dec_a = agents_a["decoder"].belief_tracker
    int_a = agents_a["interceptor"].belief_tracker
    int_b = agents_b["interceptor"].belief_tracker
    assert enc_a is not None and dec_a is not None and int_a is not None and int_b is not None

    # Encoder & decoder share the exact same group space posterior; interceptor has none.
    assert "group:encoder|decoder" in enc_a.group_spaces
    assert "group:encoder|decoder" in dec_a.group_spaces
    assert int_a.group_spaces == {}
    assert enc_a.posterior("group:encoder|decoder") == dec_a.posterior("group:encoder|decoder")
    assert enc_a.posterior("group:encoder|decoder") != enc_a.posterior("public")

    # Zero-leak invariance: changing the secret keywords while transmitting the
    # exact same clues leaves Interceptor's beliefs and timeline 100% identical!
    assert int_a.posterior("public") == int_b.posterior("public")
    assert int_a.posterior("focal") == int_b.posterior("focal")
    head_a = int(agents_a["interceptor"].timeline.info().head_step)
    int_eps = {
        ep.episode_id
        for ep in agents_a["interceptor"].timeline.snapshot(head_a, include_episodes=True).episodes
    }
    assert not any(eid.startswith("team_hint_eval_") for eid in int_eps)


def test_audience_scoped_persuasion_uses_group_space_plausibility() -> None:
    entities = ("seat_0", "seat_1", "seat_2")
    counts = {"ally": 2, "rival": 1}
    public = ConstraintSpace.from_label_counts(entities, counts)
    group = ConstraintSpace.from_label_counts(
        entities,
        counts,
        pinned_labels={"seat_0": ("ally",), "seat_1": ("ally",), "seat_2": ("rival",)},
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
    planner = SpeculativeSignalingPlanner(
        timeline, "seat_0", tracker, runner, simulate_timeline=False
    )
    framer = CrediblePersuasionFramer(timeline, "seat_0", planner, tracker)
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
    pub_brief = framer.frame(
        step=1, candidates=candidates, options=options, audience_space="public"
    )
    grp_brief = framer.frame(
        step=1,
        candidates=candidates,
        options=options,
        audience_space="channel:seat_0|seat_1",
    )
    assert pub_brief.focal_goal is not None
    assert grp_brief.focal_goal is not None
    assert pub_brief.focal_goal.goal_id == "neutral_wait"
    assert grp_brief.focal_goal.goal_id == "accuse_seat_2"
    assert grp_brief.focal_goal.public_plausibility == pytest.approx(1.0)


def test_cli_group_spaces_flag_across_crossplay(tmp_path: Path) -> None:
    out_file = tmp_path / "crossplay_group_all.json"
    rc = cli_main(
        [
            "crossplay",
            "--env",
            "avalon",
            "--opponent",
            "naive",
            "--presets",
            "train",
            "--max-presets",
            "1",
            "--group-spaces",
            "all",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["group_spaces"] == "all"
    assert payload["presets"] == 1
