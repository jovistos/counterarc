from __future__ import annotations

from pathlib import Path

from canonarc import POVSpec
from canonarc.engine.config import RetrievalQuery

from counterarc.archive.store import TraceArchive
from counterarc.core.match import drive_match
from counterarc.core.types import TurnDecision
from counterarc.plugins.avalon.experiment import AvalonBenchmark
from counterarc.plugins.avalon.plugin import AvalonEnvPlugin
from counterarc.plugins.avalon.presets import generate_presets
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.genome import GEN0_GENOME


def _preset(variant: str = "5p_standard", seed: int = 0) -> dict:
    return generate_presets(
        1, scenario="self_play", variant=variant, seed=seed
    )[0]


def test_live_agents_use_reasoning_brain() -> None:
    plugin = AvalonEnvPlugin(_preset())
    agents = {
        seat: CounterArcAgent(
            seat,
            seat_ids=plugin.participants(),
            fact_predicates=plugin.fact_predicates,
        )
        for seat in plugin.participants()
    }
    record = drive_match(plugin, agents)
    assert plugin.is_terminal()
    for seat, agent in agents.items():
        assert agent.belief_tracker is not None
        assert agent.coordinator is not None
        assert agent.planner is not None
        assert agent.persuasion is not None
        assert agent.belief_tracker._features_calls > 0
        assert agent.last_planning_result is not None
        assert agent.last_persuasion_brief is not None
        assert seat in record.worlds


def test_speech_turn_records_commitments_and_invokes_framer() -> None:
    plugin = AvalonEnvPlugin(_preset())
    agent = CounterArcAgent(
        "seat_0",
        seat_ids=plugin.participants(),
        public_space=plugin.public_space,
        focal_space=plugin.focal_space("seat_0"),
    )
    try:
        target = "seat_1"
        outcome = agent.generate_public_speech(
            1,
            candidates=[f"I support {target} on the public record."],
        )
        assert outcome.text
        assert agent.last_persuasion_brief is not None
        context = agent.timeline.retrieve_context(
            2,
            RetrievalQuery(
                pov=POVSpec.public(),
                top_k_episodes=16,
                top_k_voice=0,
                fallback_on_empty_mentions="all",
                skip_semantic_scoring=True,
                inclusive=True,
            ),
        )
        commitments = [
            commitment
            for episode in context.episodes
            for commitment in (episode.metadata or {}).get("commitments", ())
        ]
        assert commitments
        assert any(
            commitment["predicate"] == "support"
            and commitment["polarity"] == "affirm"
            and target in commitment["target_ids"]
            for commitment in commitments
        )
        active = agent.planner._active_commitments("seat_0", 2)
        assert active
        assert any(record.predicate == "support" for record in active)
    finally:
        agent.world.close()


def test_proposal_summary_uses_actual_seat_indices() -> None:
    plugin = AvalonEnvPlugin(_preset())
    plugin.env.quest_leader = 2
    stage = plugin._build_proposal_stage(10)
    plugin._stage = stage
    leader = plugin.seat_ids[plugin.env.get_quest_leader()]
    events = plugin.apply(
        (
            TurnDecision(
                actor_id=leader,
                stage_id=stage.stage_id,
                action_id="propose:1,3",
            ),
        )
    )
    assert "team [1, 3]" in events[0].summary
    assert events[0].payload["team"] == [1, 3]


def test_match_point_all_good_surrender_branches_are_pruned() -> None:
    plugin = AvalonEnvPlugin(_preset())
    factions = plugin.seat_factions()
    good = [seat for seat in plugin.participants() if factions[seat] == "good"]
    evil = [seat for seat in plugin.participants() if factions[seat] == "evil"]
    plugin.env.quest_results = [True, True]
    plugin.env.turn = 2
    plugin.env.round = 0
    plugin.env.phase = 0
    leader = evil[0]
    plugin.env.quest_leader = plugin.seat_index(leader)
    stage = plugin._build_proposal_stage(10)
    candidates = plugin.legal_actions(leader, stage)
    team_size = int(plugin.env.get_team_size())
    all_good_id = "propose:" + ",".join(
        str(plugin.seat_index(seat)) for seat in good[:team_size]
    )
    surrender = next(
        candidate for candidate in candidates if candidate.action_id == all_good_id
    )
    assert surrender.catastrophic
    assert any(
        branch["outcome"] == "approved" and branch["terminal"]
        for branch in surrender.outcome_branches
    )
    assert any(
        branch["outcome"] == "rejected" and not branch["terminal"]
        for branch in surrender.outcome_branches
    )
    agent = CounterArcAgent(
        leader,
        seat_ids=plugin.participants(),
        public_space=plugin.public_space,
        focal_space=plugin.focal_space(leader),
    )
    try:
        agent.observe(plugin.initial_observations(leader))
        planning = agent.planner.evaluate(
            candidates,
            step=10,
            actor_id=leader,
            legal_actions=[candidate.action_id for candidate in candidates],
        )
        assert all_good_id in planning.pruned_action_ids
        assert all_good_id not in {
            plan.action_id for plan in planning.candidates
        }
    finally:
        agent.world.close()


def test_turn_one_clean_team_lockstep_rejection_is_pruned() -> None:
    plugin = AvalonEnvPlugin(_preset())
    factions = plugin.seat_factions()
    good = [seat for seat in plugin.participants() if factions[seat] == "good"]
    plugin.env.quest_results = []
    plugin.env.turn = 0
    plugin.env.round = 0
    plugin.env.phase = 1
    plugin.env.quest_team = frozenset(
        plugin.seat_index(seat) for seat in good[:2]
    )
    stage = plugin._build_team_vote_stage(10)
    actor = good[0]
    candidates = plugin.legal_actions(actor, stage)
    assert all(
        {branch["outcome"] for branch in candidate.outcome_branches}
        == {"approved", "rejected"}
        for candidate in candidates
    )
    agent = CounterArcAgent(
        actor,
        seat_ids=plugin.participants(),
        public_space=plugin.public_space,
        focal_space=plugin.focal_space(actor),
    )
    try:
        agent.observe(plugin.initial_observations(actor))
        planning = agent.planner.evaluate(
            candidates,
            step=10,
            actor_id=actor,
            legal_actions=[candidate.action_id for candidate in candidates],
        )
        assert "reject" in planning.pruned_action_ids
        assert {plan.action_id for plan in planning.candidates} == {"approve"}
    finally:
        agent.world.close()


def test_benchmark_critiques_worlds_and_archives_psro_matrix(
    tmp_path: Path,
) -> None:
    presets = generate_presets(1, scenario="self_play", variant="5p_standard")
    archive = TraceArchive(tmp_path / "crossplay" / "archive")
    benchmark = AvalonBenchmark(opponent="naive", archive=archive)
    result = benchmark.evaluate(GEN0_GENOME, presets)
    assert result.worlds
    # Dealer role grants and synthetic group markers are intentionally filtered
    # by the critic, so world-scoped cases must never leak those false positives.
    assert not any(
        case.category == "deception_started"
        for case in result.reflective_cases
        if case.metadata.get("source") in {"omniscient", "focal"}
    )
    ref = archive.write_candidate(
        GEN0_GENOME,
        generation=0,
        index=0,
        worlds=result.worlds,
        postmortems=result.reflective_cases,
    )
    snapshots = list((ref.directory / "worlds").glob("*.sqlite"))
    assert snapshots
    assert all(snapshot.stat().st_size > 0 for snapshot in snapshots)

    psro_archive = TraceArchive(tmp_path / "psro" / "archive")
    psro_benchmark = AvalonBenchmark(
        mode="psro", opponent="naive", archive=psro_archive, seed=1
    )
    psro_benchmark.evaluate(GEN0_GENOME, presets)
    matrix = psro_archive.read_psro_payoff_matrix()
    assert matrix.get("policies")
    assert (psro_archive.root / "psro_payoff_matrix.json").is_file()
