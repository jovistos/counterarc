from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from counterarc.core.anchors import FlatTranscriptLLMParticipant
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match
from counterarc.plugins.avalon.engine import AvalonEnvException, AvalonGameEnvironment
from counterarc.plugins.avalon.env import AvalonEnvPlugin
from counterarc.plugins.avalon.naive import NaiveRuleOpponent
from counterarc.plugins.avalon.package import PACKAGE
from counterarc.plugins.avalon.presets import (
    SPLIT_DECKS,
    _default_crossplay_path,
    build_split_decks,
    generate_presets,
    load_crossplay_15_presets,
    resolve_variant,
)
from counterarc.suite.package import OpponentBuildContext


def _preset(variant: str, index: int = 0) -> dict[str, Any]:
    return generate_presets(3, scenario="self_play", variant=variant, seed=index)[index]


def _run_match(preset: dict[str, Any]) -> dict[str, Any]:
    env = AvalonGameEnvironment.from_presets(preset)
    opponents = [
        NaiveRuleOpponent(env, seat, rng_seed=seat)
        for seat in range(int(preset["num_players"]))
    ]
    guard = 0
    while not env.done:
        guard += 1
        if guard > 1_000:
            raise RuntimeError("Avalon match did not terminate")
        if env.phase == 0:
            leader = env.get_quest_leader()
            team = opponents[leader].propose_team(env.turn)
            env.choose_quest_team(team, leader)
        elif env.phase == 1:
            mission = env.turn
            votes = [opponent.vote_on_team(env.quest_team, mission) for opponent in opponents]
            result = env.gather_team_votes(votes)
            for opponent in opponents:
                opponent.observe_team_result(mission, env.quest_team, votes, result)
        elif env.phase == 2:
            mission = env.turn
            mission_team = sorted(int(member) for member in env.quest_team)
            votes = [opponents[seat].vote_on_mission(mission_team, mission) for seat in mission_team]
            _phase, _done, _success, num_fails = env.gather_quest_votes(votes)
            for opponent in opponents:
                opponent.observe_mission(mission_team, mission, num_fails)
        elif env.phase == 3:
            assassin = env.get_assassin()
            target = opponents[assassin].assassinate()
            env.choose_assassination_target(assassin, target)
        else:
            raise AssertionError(f"unexpected phase {env.phase}")
    return {
        "good_won": bool(env.good_victory),
        "quests": list(env.quest_results),
        "phase": int(env.phase),
    }


def test_variant_schedules_and_quest_four_two_fail_rule() -> None:
    for variant in ("5p_standard", "6p_percival_morgana", "7p_mordred", "7p_oberon"):
        env = AvalonGameEnvironment.from_presets(_preset(variant))
        info = resolve_variant(variant)[1]
        assert tuple(env.num_players_for_quest) == tuple(info["team_sizes"])
        assert tuple(env.num_fails_for_quest) == tuple(info["fails_required"])
    for variant in ("7p_mordred", "7p_oberon"):
        env = AvalonGameEnvironment.from_presets(_preset(variant))
        env.phase = 2
        env.turn = 3
        env.quest_results = []
        phase, done, success, num_fails = env.gather_quest_votes([0, 1, 1, 1])
        assert num_fails == 1
        assert success is True
        assert phase == 0
        assert done is False
        env_fail = AvalonGameEnvironment.from_presets(_preset(variant, 1))
        env_fail.phase = 2
        env_fail.turn = 3
        env_fail.quest_results = []
        _phase, _done, success, num_fails = env_fail.gather_quest_votes([0, 0, 1, 1])
        assert num_fails == 2
        assert success is False


def test_instance_state_isolation_and_no_global_rng_poisoning() -> None:
    preset_a = {
        "num_players": 5,
        "quest_leader": 0,
        "role_names": ["Merlin", "Assassin", "Minion", "Servant", "Servant"],
    }
    preset_b = {
        "num_players": 5,
        "quest_leader": 1,
        "role_names": ["Servant", "Servant", "Merlin", "Assassin", "Minion"],
    }
    env_a = AvalonGameEnvironment.from_presets(preset_a, seed=0)
    env_b = AvalonGameEnvironment.from_presets(preset_b, seed=0)
    assert env_a.role_names != env_b.role_names
    assert env_a.roles is not env_b.roles
    assert not hasattr(AvalonGameEnvironment, "roles")
    assert env_a.quest_leader == 0
    assert env_b.quest_leader == 1
    env_a.phase = 2
    env_a.done = True
    assert env_b.phase == 0
    assert env_b.done is False

    random.seed(77)
    python_state = random.getstate()
    numpy_state = np.random.get_state(legacy=True)
    _ = NaiveRuleOpponent(env_a, 0, rng_seed=5)
    assert random.getstate() == python_state
    env_c = AvalonGameEnvironment.from_num_players(5, seed=3)
    env_d = AvalonGameEnvironment.from_num_players(5, seed=3)
    assert env_c.role_names == env_d.role_names
    _ = env_c.reset()
    assert env_b.phase == 0
    numpy_after = np.random.get_state(legacy=True)
    assert isinstance(numpy_state, tuple) and isinstance(numpy_after, tuple)
    assert numpy_state[0] == numpy_after[0]
    assert np.array_equal(numpy_state[1], numpy_after[1])


def test_role_visibility_for_all_variants() -> None:
    env = AvalonGameEnvironment.from_presets(
        {
            "num_players": 5,
            "quest_leader": 0,
            "role_names": ["Merlin", "Assassin", "Minion", "Servant", "Servant"],
        }
    )
    sides = env.get_partial_sides(0)
    assert sides[1] == 0 and sides[2] == 0 and sides[3] == 1

    env6 = AvalonGameEnvironment.from_presets(
        {
            "num_players": 6,
            "quest_leader": 0,
            "role_names": ["Merlin", "Percival", "Servant", "Assassin", "Morgana", "Servant"],
        }
    )
    percival_sides = env6.get_partial_sides(1)
    assert percival_sides == [-1, 1, -1, -1, -1, -1]
    merlin_sides = env6.get_partial_sides(0)
    assert merlin_sides[3] == 0 and merlin_sides[4] == 0
    morgana_sides = env6.get_partial_sides(4)
    assert morgana_sides[3] == 0

    env7 = AvalonGameEnvironment.from_presets(
        {
            "num_players": 7,
            "quest_leader": 0,
            "role_names": [
                "Merlin",
                "Percival",
                "Servant",
                "Assassin",
                "Morgana",
                "Mordred",
                "Servant",
            ],
        }
    )
    merlin7 = env7.get_partial_sides(0)
    assert merlin7[3] == 0 and merlin7[4] == 0
    assert merlin7[5] == -1
    assert merlin7[1] == -1

    env7_oberon = AvalonGameEnvironment.from_presets(
        {
            "num_players": 7,
            "quest_leader": 0,
            "role_names": [
                "Merlin",
                "Servant",
                "Servant",
                "Assassin",
                "Minion",
                "Oberon",
                "Servant",
            ],
        }
    )
    assassin_sides = env7_oberon.get_partial_sides(3)
    assert assassin_sides[4] == 0
    assert assassin_sides[5] == -1
    assert env7_oberon.get_partial_sides(5) == [-1, -1, -1, -1, -1, 0, -1]


def test_all_four_variants_complete_matches_concurrently() -> None:
    presets = [_preset(variant, 0) for variant in (
        "5p_standard",
        "6p_percival_morgana",
        "7p_mordred",
        "7p_oberon",
    )]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(_run_match, presets))
    assert len(results) == 4
    for result in results:
        assert len(result["quests"]) == 5 or result["quests"].count(False) == 3 or result["quests"].count(True) == 3


def test_flat_transcript_stub_opponent_completes_matches() -> None:
    for variant in ("5p_standard", "7p_oberon"):
        env = AvalonEnvPlugin(_preset(variant, 1), seed=1)
        ctx = OpponentBuildContext(seed=1, client=LLMClient(provider="stub"))
        agents = {
            seat: PACKAGE.opponents["a0"].builder(env, seat, ctx)
            for seat in env.participants()
        }
        assert all(isinstance(agent, FlatTranscriptLLMParticipant) for agent in agents.values())
        record = drive_match(env, agents)
        assert env.is_terminal()
        assert isinstance(env.env.good_victory, bool)
        assert record.communication_stages_seen > 0


def test_quest_team_votes_fix_and_error_checks() -> None:
    env = AvalonGameEnvironment.from_presets(_preset("5p_standard"))
    env.phase = 1
    env.round = 0
    env.gather_team_votes([1, 1, 1, 0, 0])
    assert env.get_quest_team_votes() == [1, 1, 1, 0, 0]
    with pytest.raises(AvalonEnvException):
        env.choose_quest_team([0, 1, 2], env.get_quest_leader())


def test_split_decks_are_deterministic_disjoint_and_balanced() -> None:
    rebuilt = build_split_decks(seed=0)
    assert rebuilt == SPLIT_DECKS
    identities: dict[str, set[tuple[str, ...]]] = {name: set() for name in ("train", "val", "holdout")}
    for split, presets in SPLIT_DECKS.items():
        for preset in presets:
            identities[split].add(tuple(preset["role_names"]))
    assert len(identities["train"] & identities["val"]) == 0
    assert len(identities["train"] & identities["holdout"]) == 0
    assert len(identities["val"] & identities["holdout"]) == 0
    assert len(SPLIT_DECKS["train"]) == 12
    assert len(SPLIT_DECKS["val"]) == 6
    assert len(SPLIT_DECKS["holdout"]) == 35


def test_crossplay_compatibility_loader_matches_upstream_file(tmp_path: Path) -> None:
    sample_path = tmp_path / "presets_5p_crossplay_15_seed0.json"
    sample_path.write_text(
        json.dumps(generate_presets(15, scenario="self_play", variant="5p_standard", seed=0)),
        encoding="utf-8",
    )
    presets = load_crossplay_15_presets(sample_path)
    assert len(presets) == 15
    assert all(preset["num_players"] == 5 for preset in presets)
    assert all(preset["role_names"][0] in {"Merlin", "Assassin", "Minion", "Servant"} for preset in presets)

    if _default_crossplay_path().is_file():
        upstream = load_crossplay_15_presets()
        assert len(upstream) == 15
        assert all(preset["num_players"] == 5 for preset in upstream)
