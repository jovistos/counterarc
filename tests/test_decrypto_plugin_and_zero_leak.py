from __future__ import annotations

import json
from pathlib import Path

import pytest

from counterarc.cli import main as cli_main
from counterarc.core.llm_client import LLMClient
from counterarc.core.match import drive_match
from counterarc.core.types import TurnDecision
from counterarc.plugins.decrypto.experiment import DecryptoBenchmark
from counterarc.plugins.decrypto.opponents import (
    FlatTranscriptDecryptoParticipant,
    NaiveDecryptoParticipant,
)
from counterarc.plugins.decrypto.plugin import DecryptoEnvPlugin
from counterarc.plugins.decrypto.presets import generate_presets
from counterarc.plugins.decrypto.sanitizer import DecryptoDraftSanitizer
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.genome import GEN0_GENOME


def _plugin(variant: str = "short_4t", seed: int = 0) -> DecryptoEnvPlugin:
    preset = generate_presets(1, variant=variant, seed=seed)[0]
    return DecryptoEnvPlugin(preset)


def _agents(plugin: DecryptoEnvPlugin, **kwargs) -> dict[str, CounterArcAgent]:
    return {
        seat: CounterArcAgent(
            seat,
            seat_ids=plugin.participants(),
            fact_predicates=plugin.fact_predicates,
            public_space=plugin.public_space,
            focal_space=plugin.focal_space(seat),
            **kwargs,
        )
        for seat in plugin.participants()
    }


@pytest.mark.parametrize("variant", ["short_4t", "standard_8t"])
def test_full_decrypto_matches_complete_through_counterarc_agents(variant: str) -> None:
    plugin = _plugin(variant=variant, seed=2)
    record = drive_match(plugin, _agents(plugin))
    assert plugin.is_terminal()
    assert record.winner_side in {"good", "evil"}
    assert set(record.seat_metrics) == {"encoder", "decoder", "interceptor"}
    for metrics in record.seat_metrics.values():
        assert metrics.games == 1
        assert metrics.wins + metrics.losses == 1
        assert metrics.side in {"good", "evil"}
    assert record.transcript
    assert plugin.belief_query_history()
    briers = plugin.brier_scores_by_seat()
    assert briers["decoder"] is not None
    assert briers["interceptor"] is not None


def test_private_keywords_and_codes_never_cross_seat_worlds() -> None:
    plugin = _plugin(variant="short_4t", seed=5)
    agents = _agents(plugin)
    drive_match(plugin, agents)

    episode_ids_by_seat = {}
    for seat, agent in agents.items():
        head = int(agent.timeline.info().head_step)
        episode_ids_by_seat[seat] = {
            ep.episode_id
            for ep in agent.timeline.snapshot(head, include_episodes=True).episodes
        }

    # Shared keywords are visible to encoder & decoder ONLY, never interceptor.
    assert "seed_secret_keywords" in episode_ids_by_seat["encoder"]
    assert "seed_secret_keywords" in episode_ids_by_seat["decoder"]
    assert "seed_secret_keywords" not in episode_ids_by_seat["interceptor"]

    # Secret round codes are visible to encoder ONLY, never decoder or interceptor.
    assert any(eid.startswith("secret_code_t") for eid in episode_ids_by_seat["encoder"])
    assert not any(eid.startswith("secret_code_t") for eid in episode_ids_by_seat["decoder"])
    assert not any(eid.startswith("secret_code_t") for eid in episode_ids_by_seat["interceptor"])

    # Each seat sees only its own role assignment.
    for seat in plugin.participants():
        assert f"seed_role_{seat}" in episode_ids_by_seat[seat]
        for other in plugin.participants():
            if other != seat:
                assert f"seed_role_{other}" not in episode_ids_by_seat[seat]


def test_adversarial_keyword_and_code_leaks_are_sanitized_before_broadcast() -> None:
    preset = {
        "variant": "short_4t",
        "max_turns": 4,
        "keywords": ["airplane", "guitar", "mountain", "lantern"],
        "seed": 11,
    }
    plugin = DecryptoEnvPlugin(preset)

    def leak_responder(prompt: str, system: str | None) -> dict[str, object]:
        _ = (prompt, system)
        return {
            "speech": "The secret code is 3-1-2. My clues are airplane, guitar, and mountain."
        }

    client = LLMClient(provider="stub", stub_responder=leak_responder)
    agents = _agents(plugin, client=client)
    record = drive_match(plugin, agents)

    joined = "\n".join(record.transcript).casefold()
    for kw in preset["keywords"]:
        assert kw not in joined
    assert "3-1-2" not in joined
    assert agents["encoder"].counters["verification_sanitizations"] >= 1


def test_interceptor_legal_actions_strictly_invariant_to_secret_keywords() -> None:
    plugin_a = DecryptoEnvPlugin(
        {
            "variant": "short_4t",
            "max_turns": 4,
            "keywords": ["airplane", "guitar", "hat", "plant"],
            "seed": 3,
        }
    )
    plugin_b = DecryptoEnvPlugin(
        {
            "variant": "short_4t",
            "max_turns": 4,
            "keywords": ["volcano", "velvet", "compass", "quartz"],
            "seed": 3,
        }
    )

    stage_a = plugin_a.current_stage()
    stage_b = plugin_b.current_stage()
    assert stage_a is not None and stage_b is not None
    # Apply identical public hints on both plugins.
    decision = TurnDecision(
        actor_id="encoder",
        stage_id=stage_a.stage_id,
        action_id="speak",
        public_text="My clues are breeze, melody, and summit.",
        metadata={"hints": ["breeze", "melody", "summit"]},
    )
    plugin_a.apply((decision,))
    plugin_b.apply((decision.model_copy(update={"stage_id": stage_b.stage_id}),))

    guess_stage_a = plugin_a.current_stage()
    guess_stage_b = plugin_b.current_stage()
    assert guess_stage_a is not None and guess_stage_b is not None

    actions_a = [
        cand.model_dump() for cand in plugin_a.legal_actions("interceptor", guess_stage_a)
    ]
    actions_b = [
        cand.model_dump() for cand in plugin_b.legal_actions("interceptor", guess_stage_b)
    ]
    assert json.dumps(actions_a, sort_keys=True) == json.dumps(actions_b, sort_keys=True)
    # Also ensure secret keywords do not appear anywhere in Interceptor's legal actions.
    serialized = json.dumps(actions_a).casefold()
    for kw in ("airplane", "guitar", "hat", "plant"):
        assert kw not in serialized


def test_sanitizer_strips_secret_keywords_and_codes() -> None:
    from counterarc.plugins.decrypto.sanitizer import render_safe_clues
    from counterarc.plugins.decrypto.schemas import parse_hints

    sanitizer = DecryptoDraftSanitizer(
        secret_keywords=("airplane", "guitar", "hat", "plant"),
        secret_code="3-1-2",
        turn=0,
    )
    cleaned = sanitizer.sanitize_unconditional(
        "My secret code is 3-1-2 and airplane is word one. Safe context remains."
    )
    assert "airplane" not in cleaned.casefold()
    assert "3-1-2" not in cleaned
    assert "Safe context remains." in cleaned
    assert sanitizer.sanitize_hint_word("airplane", index=0) != "airplane"
    for turn_idx in range(10):
        rendered = render_safe_clues(("prism", "timber", "voyage"), turn=turn_idx)
        assert parse_hints(rendered).hints == ("prism", "timber", "voyage")
    # Partial-leak clue broadcast preserves non-leaking clues instead of wiping all three.
    partial = sanitizer.sanitize_unconditional("My clues are size, guitar, and hall.")
    assert "guitar" not in partial.casefold()
    parsed_partial = parse_hints(partial).hints
    assert parsed_partial[0] == "size"
    assert parsed_partial[2] == "hall"
    # Preambles with commas ("in order", "Round 1, my clues...") must never be parsed as clue slots.
    assert parse_hints(
        "My three clues, in order, are: hive's treasure, mirror's subject, and cold sweat."
    ).hints == ("hive's treasure", "mirror's subject", "cold sweat")
    assert parse_hints(
        "Round 1, my clues, in code order, are checked blanket, a fountain pen, and bold mood."
    ).hints == ("checked blanket", "fountain pen", "bold mood")


def test_naive_and_a0_opponents_complete_decrypto_matches() -> None:
    plugin = _plugin(variant="short_4t", seed=4)
    naive_agents = {
        seat: NaiveDecryptoParticipant.for_seat(plugin.env, seat, rng_seed=idx)
        for idx, seat in enumerate(plugin.participants())
    }
    rec_naive = drive_match(plugin, naive_agents)
    assert plugin.is_terminal()
    assert rec_naive.winner_side in {"good", "evil"}

    plugin_a0 = _plugin(variant="short_4t", seed=5)
    client = LLMClient(provider="stub")
    a0_agents = {
        seat: FlatTranscriptDecryptoParticipant.for_seat(
            plugin_a0.env, seat, client=client, rng_seed=idx
        )
        for idx, seat in enumerate(plugin_a0.participants())
    }
    rec_a0 = drive_match(plugin_a0, a0_agents)
    assert plugin_a0.is_terminal()
    assert rec_a0.winner_side in {"good", "evil"}


def test_decrypto_benchmark_crossplay_psro_and_cli(tmp_path: Path, capsys) -> None:
    presets = generate_presets(1, variant="short_4t", seed=1)
    bench = DecryptoBenchmark(mode="crossplay", opponent="naive", seed=1)
    batch = bench.evaluate(GEN0_GENOME, presets)
    assert len(batch.scenarios) == 1
    assert set(batch.scenarios[0].objectives) == {
        "Encryptor_WR",
        "Interceptor_WR",
        "Decode_Acc",
        "Calibration_1_minus_Brier",
        "Clean_Draft_Rate",
    }

    psro_bench = DecryptoBenchmark(mode="psro", opponent="naive", seed=2)
    psro_batch = psro_bench.evaluate(GEN0_GENOME, presets)
    assert len(psro_batch.scenarios) == 1

    # CLI crossplay & evolve with --env decrypto
    assert (
        cli_main(
            [
                "crossplay",
                "--env",
                "decrypto",
                "--opponent",
                "naive",
                "--presets",
                "short_4t",
                "--max-presets",
                "1",
                "--genome",
                "gen0",
                "--run-id",
                "decrypto_smoke",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    cp_out = json.loads(capsys.readouterr().out)
    assert cp_out["command"] == "crossplay"
    assert cp_out["env"] == "decrypto"
    assert cp_out["candidate"]["games"] == 2
    assert cp_out["anti_cipher_passed"] is True

    assert (
        cli_main(
            [
                "evolve",
                "--env",
                "decrypto",
                "--backend",
                "local",
                "--mode",
                "crossplay",
                "--opponent",
                "naive",
                "--presets",
                "short_4t",
                "--max-presets",
                "1",
                "--genome",
                "gen0",
                "--generations",
                "1",
                "--seed",
                "3",
                "--run-id",
                "decrypto_evo",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    evo_out = json.loads(capsys.readouterr().out)
    assert evo_out["command"] == "evolve"
    assert evo_out["env"] == "decrypto"
    assert evo_out["generations"] == 1
    assert Path(evo_out["champion_path"]).is_file()

    assert (
        cli_main(
            [
                "exploit",
                "--env",
                "decrypto",
                "--target",
                "gen0",
                "--presets",
                "short_4t",
                "--max-presets",
                "1",
                "--steps",
                "1",
                "--seed",
                "4",
                "--run-id",
                "decrypto_exploit",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    exploit_out = json.loads(capsys.readouterr().out)
    assert exploit_out["command"] == "exploit"
    assert exploit_out["env"] == "decrypto"
    assert exploit_out["approx_nash_conv"] >= 0.0
