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
    for space in (plugin.public_space, *plugin.focal_role_spaces.values()):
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
