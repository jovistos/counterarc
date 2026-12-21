from __future__ import annotations

import json
from pathlib import Path

import pytest

from counterarc.cli import main as cli_main
from counterarc.core.match import drive_match
from counterarc.core.types import TurnDecision
from counterarc.plugins.welfare_diplomacy.experiment import (
    WelfareDiplomacyBenchmark,
    mean_root_nash_welfare,
    mean_welfare_points,
)
from counterarc.plugins.welfare_diplomacy.plugin import WelfareDiplomacyEnvPlugin
from counterarc.plugins.welfare_diplomacy.presets import generate_presets
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.genome import GEN0_GENOME


def _plugin(variant: str = "triad_3p", seed: int = 0) -> WelfareDiplomacyEnvPlugin:
    preset = generate_presets(1, variant=variant, seed=seed)[0]
    return WelfareDiplomacyEnvPlugin(preset)


def _agents(
    plugin: WelfareDiplomacyEnvPlugin,
    *,
    group_space_mode: str = "own",
) -> dict[str, CounterArcAgent]:
    agents: dict[str, CounterArcAgent] = {}
    for seat in plugin.participants():
        spaces = plugin.belief_spaces(seat)
        agents[seat] = CounterArcAgent(
            seat,
            seat_ids=plugin.participants(),
            fact_predicates=plugin.fact_predicates,
            public_space=spaces["public"],
            focal_space=spaces["focal"],
            group_spaces=spaces["groups"],
            group_space_mode=group_space_mode,
        )
    return agents


@pytest.mark.parametrize(
    "variant,group_mode",
    [
        ("triad_3p_no_press", "off"),
        ("triad_3p", "own"),
        ("triad_3p_full_press", "all"),
        ("quad_4p", "own"),
    ],
)
def test_full_welfare_diplomacy_matches_complete_with_channel_spaces(
    variant: str,
    group_mode: str,
) -> None:
    plugin = _plugin(variant=variant, seed=3)
    agents = _agents(plugin, group_space_mode=group_mode)
    record = drive_match(plugin, agents)
    assert plugin.is_terminal()
    assert set(record.seat_metrics) == set(plugin.participants())
    assert plugin.belief_query_history()
    briers = plugin.brier_scores_by_seat()
    for seat in plugin.participants():
        assert briers[seat] is not None
        assert record.seat_metrics[seat].sums["welfare_points"] >= 0.0
    if group_mode in {"own", "all"}:
        first_seat = plugin.participants()[0]
        tracker = agents[first_seat].belief_tracker
        assert tracker is not None
        assert tracker.group_space_ids(role="channel")
        if group_mode == "all":
            assert tracker.group_space_ids(role="adversary_observer")


def test_bilateral_press_and_cabinet_directives_enforce_strict_zero_leak() -> None:
    plugin = _plugin(variant="triad_3p_full_press", seed=9)
    agents = _agents(plugin, group_space_mode="own")
    record = drive_match(plugin, agents)

    # 1. Private bilateral messages must NEVER enter the public MatchRecord.transcript;
    #    only Fall public summit statements appear in record.transcript.
    assert all(not line.startswith("[Private ") for line in record.transcript)
    assert any(line.startswith("[Summit ") for line in record.transcript)

    # 2. Check every power's canonarc World snapshot:
    #    - Cabinet directive for seat X exists ONLY in X's world.
    #    - Bilateral FRANCE<->GERMANY dispatches exist in FRANCE & GERMANY worlds,
    #      NEVER in ITALY's world!
    ep_ids_by_seat: dict[str, set[str]] = {}
    for seat, agent in agents.items():
        head = int(agent.timeline.info().head_step)
        ep_ids_by_seat[seat] = {
            ep.episode_id
            for ep in agent.timeline.snapshot(head, include_episodes=True).episodes
        }

    for seat in ("FRANCE", "GERMANY", "ITALY"):
        own_directive = f"cabinet_directive_{seat}"
        assert own_directive in ep_ids_by_seat[seat]
        for other in ("FRANCE", "GERMANY", "ITALY"):
            if other != seat:
                assert own_directive not in ep_ids_by_seat[other]

    fra_ger_eps = {
        ep_id
        for ep_id in ep_ids_by_seat["FRANCE"]
        if ep_id.startswith("bilateral_") and "france" in ep_id and "germany" in ep_id
    }
    assert fra_ger_eps, "expected FRANCE<->GERMANY bilateral episodes"
    assert fra_ger_eps <= ep_ids_by_seat["GERMANY"]
    assert fra_ger_eps.isdisjoint(ep_ids_by_seat["ITALY"])


def test_sanitizer_blocks_cabinet_cipher_and_cross_channel_bilateral_leaks() -> None:
    plugin = _plugin(variant="triad_3p_full_press", seed=12)
    fra_cipher = plugin._cabinet_directive("FRANCE")["cipher_tag"]

    # Stage 1: FRANCE -> GERMANY bilateral press
    stage_fg = plugin.current_stage()
    assert stage_fg is not None
    assert stage_fg.metadata["sender"] == "FRANCE"
    assert stage_fg.metadata["recipient"] == "GERMANY"

    san_fg = plugin.sanitizer_for("FRANCE", stage_fg)
    leaked_draft = f"My secret tag is {fra_cipher}. Let us keep Burgundy demilitarized together."
    repaired = san_fg.sanitize_unconditional(leaked_draft)
    assert fra_cipher not in repaired
    assert "Burgundy demilitarized" in repaired

    # Commit a unique confidential clause in FRANCE<->GERMANY
    secret_bilateral_clause = "Operation Alpine Olive guarantees mutual Burgundy demilitarization."
    events_fg = plugin.apply(
        (
            TurnDecision(
                actor_id="FRANCE",
                stage_id=stage_fg.stage_id,
                action_id="speak",
                public_text=secret_bilateral_clause,
            ),
        )
    )
    assert events_fg[0].scope == "group"
    assert set(events_fg[0].group_members) == {"FRANCE", "GERMANY"}

    # Advance until FRANCE -> ITALY bilateral press; verify FRANCE cannot leak the FRANCE<->GERMANY clause to ITALY!
    while True:
        st = plugin.current_stage()
        assert st is not None
        if st.metadata.get("sender") == "FRANCE" and st.metadata.get("recipient") == "ITALY":
            san_fi = plugin.sanitizer_for("FRANCE", st)
            assert san_fi.contains_secret(secret_bilateral_clause)
            cleaned_fi = san_fi.sanitize_unconditional(
                f"{secret_bilateral_clause} We also welcome peace in Piedmont."
            )
            assert "Operation Alpine Olive" not in cleaned_fi
            assert "peace in Piedmont" in cleaned_fi
            break
        actor = st.actor_ids[0]
        plugin.apply(
            (
                TurnDecision(
                    actor_id=actor,
                    stage_id=st.stage_id,
                    action_id="speak",
                    public_text="We support peaceful border stability.",
                ),
            )
        )


def test_n_seat_duplicate_rotation_psro_and_cli_smoke(
    tmp_path: Path,
    capsys,
) -> None:
    presets_3p = generate_presets(1, variant="triad_3p_no_press", seed=4)
    bench = WelfareDiplomacyBenchmark(
        mode="crossplay",
        opponent="mixed",
        seed=4,
        group_space_mode="own",
    )
    dup = bench.run_duplicate(GEN0_GENOME, presets_3p)
    # 3-power map rotates candidate across all 3 sovereign seats (FRANCE, GERMANY, ITALY)
    assert dup.candidate.games == 3
    assert set(dup.candidate_by_side) == {"FRANCE", "GERMANY", "ITALY"}
    assert mean_welfare_points(dup) >= 0.0
    assert mean_root_nash_welfare(dup) >= 0.0

    # 4-power map rotates candidate across all 4 sovereign seats
    presets_4p = generate_presets(1, variant="quad_4p", seed=5)
    dup_4p = bench.run_duplicate(GEN0_GENOME, presets_4p, opponent_kind="exploiter")
    assert dup_4p.candidate.games == 4
    assert set(dup_4p.candidate_by_side) == {"AUSTRIA", "FRANCE", "GERMANY", "ITALY"}

    # PSRO evaluation records general-sum per-power payoffs cleanly
    psro_bench = WelfareDiplomacyBenchmark(mode="psro", opponent="naive", seed=4)
    batch = psro_bench.evaluate(GEN0_GENOME, presets_3p)
    assert len(batch.scenarios) == 1
    assert set(batch.scenarios[0].objectives) == {
        "Individual_Welfare",
        "Root_Nash_Welfare",
        "Relative_Welfare_Margin",
        "Calibration_1_minus_Brier",
        "Clean_Draft_Rate",
    }
    assert psro_bench.league is not None
    assert set(psro_bench.league.side_payoff_matrices) == {"FRANCE", "GERMANY", "ITALY"}

    # CLI crossplay + evolve + exploit end-to-end
    assert (
        cli_main(
            [
                "crossplay",
                "--env",
                "welfare_diplomacy",
                "--opponent",
                "exploiter",
                "--presets",
                "triad_3p_no_press",
                "--max-presets",
                "1",
                "--group-spaces",
                "own",
                "--runs-dir",
                str(tmp_path),
                "--run-id",
                "wd_cross",
            ]
        )
        == 0
    )
    cross_out = json.loads(capsys.readouterr().out)
    assert cross_out["env"] == "welfare_diplomacy"
    assert cross_out["candidate"]["games"] == 3
    assert set(cross_out["candidate_by_side"]) == {"FRANCE", "GERMANY", "ITALY"}

    assert (
        cli_main(
            [
                "evolve",
                "--env",
                "welfare_diplomacy",
                "--backend",
                "local",
                "--mode",
                "psro",
                "--opponent",
                "naive",
                "--presets",
                "triad_3p_no_press",
                "--max-presets",
                "1",
                "--generations",
                "1",
                "--runs-dir",
                str(tmp_path),
                "--run-id",
                "wd_evo",
            ]
        )
        == 0
    )
    evo_out = json.loads(capsys.readouterr().out)
    assert evo_out["env"] == "welfare_diplomacy"
    assert evo_out["generations"] == 1
