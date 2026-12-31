from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from counterarc.cli import load_genome, main


def _json_output(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert isinstance(data, dict)
    return data

def test_cli_crossplay_evolve_and_inspect(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            [
                "crossplay",
                "--env",
                "avalon",
                "--opponent",
                "naive",
                "--presets",
                "5p_standard",
                "--max-presets",
                "1",
                "--genome",
                "gen0",
                "--run-id",
                "smoke",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    crossplay = _json_output(capsys)
    assert crossplay["command"] == "crossplay"
    assert crossplay["candidate"]["games"] == 5
    assert "mcnemar_p" in crossplay

    assert (
        main(
            [
                "evolve",
                "--env",
                "avalon",
                "--backend",
                "local",
                "--mode",
                "crossplay",
                "--opponent",
                "naive",
                "--presets",
                "5p_standard",
                "--max-presets",
                "1",
                "--genome",
                "gen0",
                "--generations",
                "1",
                "--seed",
                "3",
                "--run-id",
                "evo",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    evolve = _json_output(capsys)
    assert evolve["command"] == "evolve"
    assert evolve["generations"] == 1
    assert evolve["pareto_size"] >= 1
    assert Path(evolve["champion_path"]).is_file()
    assert (Path(evolve["archive"]) / "ledger.jsonl").is_file()

    assert main(["inspect-archive", "--run", str(tmp_path / "evo")]) == 0
    inspected = _json_output(capsys)
    assert inspected["command"] == "inspect-archive"
    assert len(inspected["ledger"]) == evolve["history_size"]
    assert len(inspected["pareto_elites"]) >= 1

def test_cli_exploit_reports_approx_nash_conv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            [
                "exploit",
                "--env",
                "avalon",
                "--target",
                "gen0",
                "--presets",
                "5p_standard",
                "--max-presets",
                "1",
                "--steps",
                "1",
                "--seed",
                "4",
                "--run-id",
                "exploit",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    report = _json_output(capsys)
    assert report["command"] == "exploit"
    assert report["steps"] == 1
    assert report["approx_nash_conv"] >= 0.0
    assert report["target_genome_id"] == "gen0-counterarc"
    best_path = Path(report["best_response_path"])
    assert best_path.is_file()
    best_genome = load_genome(best_path)
    assert best_genome.genome_id
    assert best_genome.slots
    assert report["best_response_genome"]["genome_id"] == best_genome.genome_id
    assert set(report["regret_by_faction"])

def test_cli_evolve_supports_separate_proposer_flags_and_target_slots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            [
                "evolve",
                "--env",
                "avalon",
                "--backend",
                "local",
                "--mode",
                "crossplay",
                "--opponent",
                "naive",
                "--presets",
                "5p_standard",
                "--max-presets",
                "1",
                "--genome",
                "gen0",
                "--generations",
                "1",
                "--max-tokens",
                "384",
                "--proposer-provider",
                "stub",
                "--proposer-model",
                "stub-meta-reasoner",
                "--proposer-max-tokens",
                "4096",
                "--target-slots",
                "strategic_playbook.md,likelihood_modulator.py",
                "--run-id",
                "evo_separate_proposer",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    evolve = _json_output(capsys)
    assert evolve["proposer"]["provider"] == "stub"
    assert evolve["proposer"]["model"] == "stub-meta-reasoner"
    assert evolve["proposer"]["target_slots"] == [
        "strategic_playbook.md",
        "likelihood_modulator.py",
    ]

def test_resolve_proposer_max_tokens_defaults_to_unlimited() -> None:
    from counterarc.cli import (
        build_client,
        build_parser,
        build_proposer_client,
        resolve_proposer_max_tokens,
    )

    assert resolve_proposer_max_tokens(None) is None
    assert resolve_proposer_max_tokens(0) is None
    assert resolve_proposer_max_tokens(-1) is None
    assert resolve_proposer_max_tokens(4096) == 4096

    parser = build_parser()
    args = parser.parse_args(
        [
            "evolve",
            "--provider",
            "stub",
            "--max-tokens",
            "384",
            "--proposer-provider",
            "stub",
            "--proposer-model",
            "stub-meta",
        ]
    )
    player = build_client(args.provider, args.model, args.max_tokens)
    proposer = build_proposer_client(
        player,
        provider=args.provider,
        model=args.model,
        proposer_provider=args.proposer_provider,
        proposer_model=args.proposer_model,
        proposer_max_tokens=args.proposer_max_tokens,
        proposer_base_url=args.proposer_base_url,
        proposer_reasoning_effort=args.proposer_reasoning_effort,
    )
    assert player.max_tokens == 384
    assert proposer.max_tokens is None

def test_cli_crossplay_coalition_defense_and_selfplay(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(
            [
                "crossplay",
                "--env",
                "welfare_diplomacy",
                "--opponent",
                "exploiter",
                "--rotation-mode",
                "coalition_defense",
                "--presets",
                "triad_3p",
                "--max-presets",
                "1",
                "--genome",
                "gen0",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    coalition = _json_output(capsys)
    assert coalition["rotation_mode"] == "coalition_defense"
    assert coalition["candidate"]["games"] == 6
    assert coalition["opponent"]["games"] == 3
    assert set(coalition["candidate_by_faction"]) == {"FRANCE", "GERMANY", "ITALY"}
    assert coalition["opponent"]["counters"].get("coop_pledges_made", 0) >= 1

    assert (
        main(
            [
                "crossplay",
                "--env",
                "welfare_diplomacy",
                "--candidate-policy",
                "naive",
                "--rotation-mode",
                "selfplay",
                "--presets",
                "triad_3p",
                "--max-presets",
                "1",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    selfplay = _json_output(capsys)
    assert selfplay["rotation_mode"] == "selfplay"
    assert selfplay["candidate_policy_id"] == "naive"
    assert selfplay["candidate"]["games"] == 3
    assert selfplay["opponent"]["games"] == 0
    assert set(selfplay["candidate_by_faction"]) == {"FRANCE", "GERMANY", "ITALY"}
