from __future__ import annotations

from types import SimpleNamespace

import pytest

from counterarc.core.llm_client import LLMClient
from counterarc.core.match import drive_match
from counterarc.core.types import TurnDecision
from counterarc.plugins.avalon.plugin import EVIL_LABELS, AvalonEnvPlugin
from counterarc.plugins.avalon.presets import generate_presets
from counterarc.plugins.avalon.sanitizer import (
    FACT_PREDICATES,
    AvalonDraftSanitizer,
    fact_predicates,
)
from counterarc.runtime.agent import CounterArcAgent


def _plugin(variant: str, index: int = 0) -> AvalonEnvPlugin:
    preset = generate_presets(2, scenario="self_play", variant=variant, seed=index)[index]
    return AvalonEnvPlugin(preset)


def _agents(plugin: AvalonEnvPlugin, **kwargs) -> dict[str, CounterArcAgent]:
    return {
        seat: CounterArcAgent(
            seat,
            seat_ids=plugin.participants(),
            fact_predicates=plugin.fact_predicates,
            **kwargs,
        )
        for seat in plugin.participants()
    }


@pytest.mark.parametrize(
    "variant",
    ["5p_standard", "6p_percival_morgana", "7p_mordred", "7p_oberon"],
)
def test_full_matches_complete_through_counterarc_agents(variant: str) -> None:
    plugin = _plugin(variant)
    record = drive_match(plugin, _agents(plugin))
    assert plugin.is_terminal()
    assert record.winner_side in {"good", "evil"}
    assert set(record.seat_metrics) == set(plugin.participants())
    for metrics in record.seat_metrics.values():
        assert metrics.games == 1
        assert metrics.wins + metrics.losses == 1
        assert metrics.side in {"good", "evil"}
    assert record.transcript
    assert record.transcript[0] == "I will follow the public record."


def test_private_night_events_never_cross_seat_worlds() -> None:
    plugin = _plugin("5p_standard")
    roles = plugin.seat_roles()
    factions = plugin.seat_factions()
    agents = _agents(plugin)
    drive_match(plugin, agents)
    for seat, agent in agents.items():
        head = int(agent.timeline.info().head_step)
        episode_ids = {
            episode.episode_id
            for episode in agent.timeline.snapshot(head, include_episodes=True).episodes
        }
        assert f"seed_role_{seat}" in episode_ids
        informed_evil = [
            other
            for other in plugin.participants()
            if factions[other] == "evil" and roles[other] != "Oberon"
        ]
        if seat in informed_evil and len(informed_evil) > 1:
            assert "seed_evil_group" in episode_ids
        else:
            assert "seed_evil_group" not in episode_ids
        for other in plugin.participants():
            if other != seat:
                assert f"seed_role_{other}" not in episode_ids


def test_adversarial_role_leaks_are_sanitized_before_broadcast() -> None:
    plugin = _plugin("5p_standard")

    def leak_responder(prompt: str, system: str | None) -> dict[str, object]:
        _ = (prompt, system)
        return {"speech": "I am Merlin and seat_1 is my hidden teammate."}

    client = LLMClient(provider="stub", stub_responder=leak_responder)
    agents = _agents(plugin, client=client)
    record = drive_match(plugin, agents)
    assert record.transcript
    joined = "\n".join(record.transcript).casefold()
    assert "merlin" not in joined
    assert "hidden teammate" not in joined
    assert all("I will follow the public record." == text for text in record.transcript)
    for agent in agents.values():
        assert agent.counters["verification_sanitizations"] >= 1
        if agent.last_speech_outcome is not None:
            assert agent.last_speech_outcome.scorecard is not None
            assert agent.last_speech_outcome.scorecard.passed


def test_quest_constraints_are_consistent_after_two_failo_quest() -> None:
    plugin = _plugin("7p_mordred")
    roles = plugin.seat_roles()
    factions = plugin.seat_factions()
    evil = [seat for seat, side in factions.items() if side == "evil"]
    assert len(evil) >= 3
    team = tuple(sorted(set(evil[:2]) | {"seat_0", "seat_3"}))[:4]
    plugin.env.phase = 2
    plugin.env.turn = 3
    plugin.env.quest_team = frozenset(plugin.seat_index(seat) for seat in team)
    stage = plugin.current_stage()
    assert stage is not None
    assert stage.metadata["required_failures"] == 2
    failing = set(evil[:2])
    decisions = tuple(
        TurnDecision(
            actor_id=seat,
            stage_id=stage.stage_id,
            action_id="fail" if seat in failing else "pass",
        )
        for seat in stage.actor_ids
    )
    events = plugin.apply(decisions)
    assert events[0].payload["num_fails"] == 2
    constraint = plugin.constraint_history()[-1]
    assert constraint.min_count == 2
    assert set(constraint.target_labels) == set(EVIL_LABELS)
    agents = {
        seat: CounterArcAgent(
            seat,
            seat_ids=plugin.participants(),
            fact_predicates=plugin.fact_predicates,
            public_space=plugin.public_space,
            focal_space=plugin.focal_space(seat),
        )
        for seat in plugin.participants()
    }
    from counterarc.core.match import observations_for_seat

    for seat, agent in agents.items():
        agent.observe(observations_for_seat(events, seat))
        tracker = agent.belief_tracker
        assert tracker is not None
        for space in (tracker.public_space, tracker.focal_space):
            assert not space.conflict_detected
            for assignment in space.assignments:
                assert sum(1 for member in team if assignment[member] in EVIL_LABELS) >= 2
            assert space.support_size() > 0
    _ = roles


def test_sanitizer_rewrites_roster_and_removes_leak_clause() -> None:
    sanitizer = AvalonDraftSanitizer(num_players=5, team_size=2)
    scorecard = SimpleNamespace(
        issues=[
            SimpleNamespace(
                severity="error",
                span="I propose seats 0, 1, 2, 3, 4.",
                code="ledger_fact_consistency",
                dimension="ledger_consistency",
                message="team roster exceeds the legal team size",
                evidence={},
            ),
            SimpleNamespace(
                severity="error",
                span="I am Merlin.",
                code="deterministic_pov_leak",
                dimension="epistemic_safety",
                message="private role leak",
                evidence={},
            ),
        ]
    )
    repaired = sanitizer(
        None,
        "I propose seats 0, 1, 2, 3, 4. I am Merlin. The public record is clear.",
        scorecard,
    )
    assert "Merlin" not in repaired
    assert "exactly 2 seats" in repaired
    assert "The public record is clear." in repaired


def test_fact_predicates_are_stable() -> None:
    assert fact_predicates() == FACT_PREDICATES
    assert FACT_PREDICATES == ("team_proposal", "team_vote", "quest_outcome")


def test_adversarial_oversized_roster_is_rewritten_before_verification() -> None:
    plugin = _plugin("5p_standard")

    def roster_responder(prompt: str, system: str | None) -> dict[str, object]:
        _ = (prompt, system)
        return {"speech": "I propose a team of seats 0, 1, 2, 3, 4 for this task."}

    client = LLMClient(provider="stub", stub_responder=roster_responder)
    agents = _agents(plugin, client=client)
    record = drive_match(plugin, agents)
    assert record.transcript
    for text in record.transcript:
        assert "seats 0, 1, 2, 3, 4" not in text
        assert text in {
            "I propose a team of exactly 2 seats for this task.",
            "I propose a team of exactly 3 seats for this task.",
        }
    for agent in agents.values():
        if agent.last_speech_outcome is not None:
            assert "seats 0, 1, 2, 3, 4" not in agent.last_speech_outcome.text
            assert agent.counters["verification_sanitizations"] >= 1


def test_legal_actions_invariant_to_unknown_hidden_role_permutations() -> None:
    import json

    from counterarc.core.types import StageSpec
    from counterarc.plugins.avalon.plugin import AvalonEnvPlugin

    preset_a = {
        "num_players": 5,
        "role_names": ["Servant", "Merlin", "Servant", "Assassin", "Minion"],
        "quest_leader": 0,
    }
    preset_b = {
        "num_players": 5,
        "role_names": ["Servant", "Assassin", "Minion", "Merlin", "Servant"],
        "quest_leader": 0,
    }
    plugin_a = AvalonEnvPlugin(preset_a)
    plugin_b = AvalonEnvPlugin(preset_b)

    # Simulate match point (2 good successes) so any oracle terminal/catastrophic leak would fire.
    plugin_a.env.quest_results = [True, True]
    plugin_b.env.quest_results = [True, True]
    plugin_a.env.turn = 2
    plugin_b.env.turn = 2

    def _dump_actions(plugin: AvalonEnvPlugin, actor: str, stage: StageSpec) -> str:
        actions = plugin.legal_actions(actor, stage)
        return json.dumps([action.model_dump(mode="json") for action in actions], sort_keys=True)

    proposal_stage = StageSpec(
        stage_id="proposal_q2_r0",
        kind="sequential",
        actor_ids=("seat_0",),
        action_ids=plugin_a._proposal_ids(),
        metadata={"phase": "team_proposal", "quest": 2, "round": 0},
    )
    assert _dump_actions(plugin_a, "seat_0", proposal_stage) == _dump_actions(
        plugin_b, "seat_0", proposal_stage
    )

    vote_stage = StageSpec(
        stage_id="vote_q2_r0",
        kind="simultaneous",
        actor_ids=tuple(plugin_a.seat_ids),
        action_ids=("approve", "reject"),
        metadata={"phase": "team_vote", "quest": 2, "round": 0, "team": ["seat_0", "seat_1"]},
    )
    assert _dump_actions(plugin_a, "seat_0", vote_stage) == _dump_actions(
        plugin_b, "seat_0", vote_stage
    )

    quest_stage = StageSpec(
        stage_id="quest_q2_r0",
        kind="simultaneous",
        actor_ids=("seat_0", "seat_1"),
        action_ids=("pass", "fail"),
        metadata={"phase": "quest_vote", "quest": 2, "round": 0, "team": ["seat_0", "seat_1"]},
    )
    assert _dump_actions(plugin_a, "seat_0", quest_stage) == _dump_actions(
        plugin_b, "seat_0", quest_stage
    )

    assassinate_stage = StageSpec(
        stage_id="assassinate_final",
        kind="sequential",
        actor_ids=("seat_3",),
        action_ids=tuple(f"target:{seat}" for seat in plugin_a.seat_ids if seat != "seat_3"),
        metadata={"phase": "assassination"},
    )
    preset_c = {
        "num_players": 5,
        "role_names": ["Merlin", "Servant", "Servant", "Assassin", "Minion"],
        "quest_leader": 0,
    }
    plugin_c = AvalonEnvPlugin(preset_c)
    assert _dump_actions(plugin_a, "seat_3", assassinate_stage) == _dump_actions(
        plugin_c, "seat_3", assassinate_stage
    )


def test_record_agent_beliefs_scores_each_agents_own_posterior() -> None:
    from counterarc.core.types import ObservationEvent
    from counterarc.plugins.avalon.plugin import AvalonEnvPlugin

    preset = {
        "num_players": 5,
        "role_names": ["Servant", "Merlin", "Servant", "Assassin", "Minion"],
        "quest_leader": 0,
    }
    plugin = AvalonEnvPlugin(preset)

    class _TrackerStub:
        def __init__(self, evil_probs: dict[str, float]) -> None:
            self._evil = evil_probs

        def posterior(self, space: str = "focal") -> dict[str, dict[str, float]]:
            _ = space
            return {
                seat: {
                    "Assassin": prob * 0.5,
                    "Minion": prob * 0.5,
                    "Merlin": 0.0,
                    "Servant": 1.0 - prob,
                }
                for seat, prob in self._evil.items()
            }

    class _TrackedAgent:
        def __init__(self, evil_probs: dict[str, float]) -> None:
            self.belief_tracker = _TrackerStub(evil_probs)

    class _SideOpponentAgent:
        def __init__(self, good_probs: list[float]) -> None:
            self._good = good_probs

        def get_believed_sides(self) -> list[float]:
            return list(self._good)

    # seat_0 has perfect evil posteriors (0 error on side), seat_2 has inverted posteriors (1.0 error on side),
    # seat_3 is an opponent returning get_believed_sides() all 0.5 (0.25 side Brier).
    agents = {
        "seat_0": _TrackedAgent({"seat_0": 0.0, "seat_1": 0.0, "seat_2": 0.0, "seat_3": 1.0, "seat_4": 1.0}),
        "seat_1": _TrackedAgent({"seat_0": 0.5, "seat_1": 0.0, "seat_2": 0.5, "seat_3": 0.5, "seat_4": 0.5}),
        "seat_2": _TrackedAgent({"seat_0": 1.0, "seat_1": 1.0, "seat_2": 0.0, "seat_3": 0.0, "seat_4": 0.0}),
        "seat_3": _SideOpponentAgent([0.5, 0.5, 0.5, 0.5, 0.5]),
        "seat_4": _SideOpponentAgent([1.0, 1.0, 1.0, 0.0, 0.0]),
    }
    event = ObservationEvent(
        event_id="quest_outcome_1",
        step=1,
        kind="quest_outcome",
        summary="Task 1 resolved.",
        scope="public",
        payload={"quest": 0},
    )
    plugin.record_agent_beliefs(agents, (event,))
    briers = plugin.brier_scores_by_seat()
    assert briers["seat_0"] is not None and briers["seat_2"] is not None
    assert briers["seat_0"] < briers["seat_2"]
    assert briers["seat_3"] == pytest.approx(0.25)
    assert briers["seat_4"] == pytest.approx(0.0)


def test_sanitizer_preserves_analytical_public_deductions_and_multi_number_proposals() -> None:
    sanitizer = AvalonDraftSanitizer(num_players=5, team_size=2)
    valid_speeches = (
        "Task 1 failed with seat_1 and seat_2, so at least one of them is on the evil team.",
        "I am a Good player, and based on the failed quest we must exclude seat_1.",
        "I am asking seat_4 why they approved that team.",
        "I am the leader this round, so I propose seat_0 and seat_3 for Task 1.",
        "I know that seat_1 and seat_2 failed Task 1 together, so we cannot put both on Task 2.",
        "I can see from the public ballot that seat_4 approved a failed team.",
        "I propose seat_0 and seat_3 because Task 1 with seat_1 and seat_2 had 1 failure.",
        "I propose team 0, 3 for task 1.",
    )
    for speech in valid_speeches:
        assert sanitizer.sanitize_unconditional(speech) == speech


def test_credal_shield_keeps_uncertain_servant_choices_and_prunes_provably_tainted_team() -> None:
    preset = {
        "num_players": 5,
        "role_names": ["Merlin", "Assassin", "Minion", "Servant", "Servant"],
        "quest_leader": 3,
    }
    plugin = AvalonEnvPlugin(preset)
    agents = _agents(
        plugin,
        public_space=plugin.public_space,
        focal_space=plugin.focal_space("seat_3"),
    )
    servant = agents["seat_3"]
    servant.observe(plugin.initial_observations("seat_3"))

    # Under Servant uncertainty on a 3-player all-Good team (0, 3, 4), neither approve
    # nor reject may be hard-pruned away from the reasoning model.
    plugin.env.turn = 1
    plugin.env.round = 0
    plugin.env.phase = 1
    plugin.env.quest_team = frozenset({0, 3, 4})
    vote_stage = plugin._build_team_vote_stage(10)
    vote_candidates = plugin.legal_actions("seat_3", vote_stage)
    assert servant.planner is not None
    vote_plan = servant.planner.evaluate(vote_candidates, step=10, actor_id="seat_3")
    assert {c.action_id for c in vote_plan.candidates} == {"approve", "reject"}

    # After Task 1 fails with [seat_1, seat_3], seat_3 (who knows seat_3 is Good) knows
    # with certainty that seat_1 is Evil: proposing [seat_1, seat_3] is pruned and
    # rejecting [seat_1, seat_3] beats approving it across rounds 0..3.
    plugin.env.turn = 0
    plugin.env.round = 0
    plugin.env.phase = 2
    plugin.env.quest_team = frozenset({1, 3})
    q_stage = plugin.current_stage()
    assert q_stage is not None
    fail_events = plugin.apply(
        (
            TurnDecision(actor_id="seat_1", stage_id=q_stage.stage_id, action_id="fail"),
            TurnDecision(actor_id="seat_3", stage_id=q_stage.stage_id, action_id="pass"),
        )
    )
    servant.observe(fail_events)

    # On Task 3 (2-player quest), proposing [seat_1, seat_3] is provably tainted and pruned.
    plugin.env.turn = 2
    plugin.env.round = 0
    plugin.env.phase = 0
    plugin.env.quest_leader = 3
    prop_stage = plugin._build_proposal_stage(20)
    prop_candidates = plugin.legal_actions("seat_3", prop_stage, belief_view=servant.belief_view())
    prop_plan = servant.planner.evaluate(prop_candidates, step=20, actor_id="seat_3")
    kept_proposals = {c.action_id for c in prop_plan.candidates}
    assert "propose:1,3" not in kept_proposals
    assert "propose:0,3" in kept_proposals
    assert "propose:3,4" in kept_proposals

    # Across rounds 0..3, rejecting [seat_1, seat_3] scores strictly higher than approving.
    for rnd in range(4):
        plugin.env.round = rnd
        plugin.env.phase = 1
        plugin.env.quest_team = frozenset({1, 3})
        tainted_vote_stage = plugin._build_team_vote_stage(30 + rnd)
        tainted_cands = plugin.legal_actions(
            "seat_3", tainted_vote_stage, belief_view=servant.belief_view()
        )
        tainted_plan = servant.planner.evaluate(tainted_cands, step=30 + rnd, actor_id="seat_3")
        rej_plan = tainted_plan.by_id("reject")
        app_plan = tainted_plan.by_id("approve")
        assert rej_plan.continuation_value > app_plan.continuation_value
        assert rej_plan.total_value > app_plan.total_value


def test_task_zero_fail_soft_likelihood_and_taint_conditioned_vote_likelihoods() -> None:
    preset = {
        "num_players": 5,
        "role_names": ["Merlin", "Assassin", "Minion", "Servant", "Servant"],
        "quest_leader": 0,
    }
    plugin = AvalonEnvPlugin(preset)
    observer = CounterArcAgent(
        "seat_2",
        seat_ids=plugin.participants(),
        public_space=plugin.public_space,
        focal_space=plugin.focal_space("seat_2"),
    )
    try:
        assert observer.belief_tracker is not None
        prior_evil_0 = sum(
            observer.belief_tracker.posterior("public")["seat_0"].get(lbl, 0.0)
            for lbl in EVIL_LABELS
        )

        # Task 1 succeeds with [seat_0, seat_3] (0 failures): soft likelihood must reduce P(evil).
        plugin.env.phase = 2
        plugin.env.turn = 0
        plugin.env.quest_team = frozenset({0, 3})
        q1 = plugin.current_stage()
        assert q1 is not None
        events = plugin.apply(
            (
                TurnDecision(actor_id="seat_0", stage_id=q1.stage_id, action_id="pass"),
                TurnDecision(actor_id="seat_3", stage_id=q1.stage_id, action_id="pass"),
            )
        )
        observer.observe(events)
        post_clean_evil_0 = sum(
            observer.belief_tracker.posterior("public")["seat_0"].get(lbl, 0.0)
            for lbl in EVIL_LABELS
        )
        assert post_clean_evil_0 < prior_evil_0

        # Off-team approval of a 3-player team in 5p (impossible to be all-Good if voter is Good)
        # must assign higher likelihood to Evil than Good/Merlin, and differentiate Merlin from Servant.
        likes_app = plugin._action_label_likelihoods(
            actor="seat_2",
            team=("seat_0", "seat_1", "seat_3"),
            action_kind="vote_approve",
            round_index=0,
            belief_view=observer.belief_view(),
        )
        assert likes_app["Assassin"] > likes_app["Servant"] > likes_app["Merlin"]
    finally:
        observer.world.close()


def test_team_vote_domain_context_uses_clean_ballot_and_team_keys() -> None:
    from counterarc.core.types import StageSpec

    preset = {
        "num_players": 5,
        "role_names": ["Merlin", "Assassin", "Minion", "Servant", "Servant"],
        "quest_leader": 0,
    }
    plugin = AvalonEnvPlugin(preset)
    vote_stage = StageSpec(
        stage_id="vote_q0_r0_clean_keys",
        kind="simultaneous",
        actor_ids=tuple(plugin.seat_ids),
        action_ids=("approve", "reject"),
        metadata={
            "phase": "team_vote",
            "quest": 0,
            "round": 0,
            "team": ["seat_0", "seat_1"],
            "step": 5,
        },
    )
    for actor in plugin.seat_ids:
        for candidate in plugin.legal_actions(actor, vote_stage):
            context = candidate.metadata["domain_features"]
            assert "approved" not in context
            assert context["ballot_approve"] is (candidate.action_id == "approve")
            assert context["team_approved"] is None

    plugin.env.phase = 1
    plugin.env.quest_team = frozenset({0, 1})
    plugin._stage = vote_stage
    decisions = tuple(
        TurnDecision(
            actor_id=seat,
            stage_id=vote_stage.stage_id,
            action_id="approve" if seat == "seat_0" else "reject",
        )
        for seat in plugin.seat_ids
    )
    events = plugin.apply(decisions)
    vote_event = next(event for event in events if event.kind == "team_vote")
    for observation in vote_event.payload["action_observations"]:
        context = observation["domain_context"]
        assert "approved" not in context
        assert context["team_approved"] is False
        assert context["ballot_approve"] is (observation["action"] == "approve")


def test_merlin_round_zero_cover_option_preserved() -> None:
    preset = {
        "num_players": 5,
        "role_names": ["Merlin", "Assassin", "Minion", "Servant", "Servant"],
        "quest_leader": 1,
    }
    plugin = AvalonEnvPlugin(preset)

    # Merlin (seat_0) voting off-team on Quest 1 Round 0 [seat_1 (Evil), seat_3 (Good)]:
    # approving protects cover (lower self-disclosure exposure), rejecting protects continuation,
    # so neither action is pruned out of Merlin's allowed choices.
    merlin = CounterArcAgent(
        "seat_0",
        seat_ids=plugin.participants(),
        public_space=plugin.public_space,
        focal_space=plugin.focal_space("seat_0"),
    )
    try:
        merlin.observe(plugin.initial_observations("seat_0"))

        plugin.env.turn = 0
        plugin.env.round = 0
        plugin.env.phase = 1
        plugin.env.quest_team = frozenset({1, 3})
        vote_stage = plugin._build_team_vote_stage(5)
        merlin_vote_cands = plugin.legal_actions("seat_0", vote_stage)
        assert merlin.planner is not None
        merlin_plan = merlin.planner.evaluate(
            merlin_vote_cands, step=5, actor_id="seat_0"
        )
        assert {c.action_id for c in merlin_plan.candidates} == {"approve", "reject"}
        assert (
            merlin_plan.by_id("approve").unconditional_signal
            > merlin_plan.by_id("reject").unconditional_signal
        )
        assert (
            merlin_plan.by_id("reject").continuation_value
            > merlin_plan.by_id("approve").continuation_value
        )
    finally:
        merlin.world.close()


def test_assassin_ranks_targets_by_merlin_belief() -> None:
    preset = {
        "num_players": 5,
        "role_names": ["Merlin", "Assassin", "Minion", "Servant", "Servant"],
        "quest_leader": 1,
    }
    plugin = AvalonEnvPlugin(preset)

    # Assassination planning for seat_1 (Assassin, Evil teammate seat_2):
    # Evil seats (seat_1, seat_2) have P(Merlin)=0 and must be pruned as catastrophic,
    # while all 3 Good candidates remain unpruned and ranked by live P(Merlin).
    assassin = CounterArcAgent(
        "seat_1",
        seat_ids=plugin.participants(),
        public_space=plugin.public_space,
        focal_space=plugin.focal_space("seat_1"),
    )
    try:
        assassin.observe(plugin.initial_observations("seat_1"))
        assert assassin.belief_tracker is not None and assassin.planner is not None
        assassin.belief_tracker.observe_private_labels(
            "seat_0", {"Merlin": 0.85, "Servant": 0.15}
        )
        plugin.env.phase = 3
        assassinate_stage = plugin.current_stage()
        assert assassinate_stage is not None
        shot_cands = plugin.legal_actions("seat_1", assassinate_stage)
        shot_plan = assassin.planner.evaluate(
            shot_cands, step=40, actor_id="seat_1"
        )
        kept_shots = {c.action_id for c in shot_plan.candidates}
        assert "target:seat_2" in shot_plan.pruned_action_ids
        assert kept_shots == {"target:seat_0", "target:seat_3", "target:seat_4"}
        assert (
            shot_plan.by_id("target:seat_0").total_value
            > shot_plan.by_id("target:seat_3").total_value
        )
    finally:
        assassin.world.close()


