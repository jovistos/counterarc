from __future__ import annotations

import json
from pathlib import Path

import pytest

from counterarc.cli import main as cli_main
from counterarc.core.llm_client import LLMClient
from counterarc.core.match import drive_match
from counterarc.core.types import TurnDecision
from counterarc.plugins.leduc.experiment import LeducBenchmark
from counterarc.plugins.leduc.opponents import (
    FlatTranscriptLeducParticipant,
    NaiveLeducParticipant,
)
from counterarc.plugins.leduc.plugin import LeducEnvPlugin
from counterarc.plugins.leduc.presets import generate_presets
from counterarc.plugins.leduc.sanitizer import LeducDraftSanitizer
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.genome import GEN0_GENOME


def _plugin(variant: str = "standard", seed: int = 0) -> LeducEnvPlugin:
    preset = generate_presets(1, variant=variant, seed=seed)[0]
    return LeducEnvPlugin(preset)


def _agents(plugin: LeducEnvPlugin, **kwargs) -> dict[str, CounterArcAgent]:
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


@pytest.mark.parametrize("variant", ["standard", "table_talk", "deep_raises"])
def test_full_leduc_matches_complete_through_counterarc_agents(variant: str) -> None:
    plugin = _plugin(variant=variant, seed=2)
    record = drive_match(plugin, _agents(plugin))
    assert plugin.is_terminal()
    assert set(record.seat_metrics) == {"player_0", "player_1"}
    p0_bb = record.seat_metrics["player_0"].sums["payoff_bb"]
    p1_bb = record.seat_metrics["player_1"].sums["payoff_bb"]
    assert p0_bb + p1_bb == pytest.approx(0.0)
    assert plugin.belief_query_history()
    briers = plugin.brier_scores_by_seat()
    assert briers["player_0"] is not None
    assert briers["player_1"] is not None


def test_private_hole_cards_never_cross_seat_worlds() -> None:
    plugin = _plugin(variant="standard", seed=5)
    agents = _agents(plugin)
    drive_match(plugin, agents)

    ep_ids: dict[str, set[str]] = {}
    for seat, agent in agents.items():
        head = int(agent.timeline.info().head_step)
        ep_ids[seat] = {
            ep.episode_id
            for ep in agent.timeline.snapshot(head, include_episodes=True).episodes
        }

    assert "private_hole_card_player_0" in ep_ids["player_0"]
    assert "private_hole_card_player_0" not in ep_ids["player_1"]
    assert "private_hole_card_player_1" in ep_ids["player_1"]
    assert "private_hole_card_player_1" not in ep_ids["player_0"]

    assert "seed_role_player_0" in ep_ids["player_0"]
    assert "seed_role_player_0" not in ep_ids["player_1"]
    assert "seed_role_player_1" in ep_ids["player_1"]
    assert "seed_role_player_1" not in ep_ids["player_0"]


def test_bayesian_card_removal_after_public_card_reveal() -> None:
    plugin = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["SK", "HJ"],
            "public_card": "SQ",
            "small_blind_player": 0,
            "seed": 0,
        }
    )
    agents = _agents(plugin)
    from counterarc.core.match import observations_for_seat

    for seat, agent in agents.items():
        agent.observe(plugin.initial_observations(seat))

    # Before public card reveal: focal_space assigns 1.0 to own card.
    t0 = agents["player_0"].belief_tracker
    t1 = agents["player_1"].belief_tracker
    assert t0 is not None and t1 is not None
    m0 = t0.focal_space.marginals()
    assert m0["player_0"]["SK"] == pytest.approx(1.0)
    assert m0["player_1"]["SQ"] > 0.0

    # Complete round 0 (call -> check) to reveal public card SQ.
    s1 = plugin.current_stage()
    assert s1 is not None
    e1 = plugin.apply((TurnDecision(actor_id="player_0", stage_id=s1.stage_id, action_id="call"),))
    for seat, agent in agents.items():
        agent.observe(observations_for_seat(e1, seat))
    s2 = plugin.current_stage()
    assert s2 is not None
    e2 = plugin.apply((TurnDecision(actor_id="player_1", stage_id=s2.stage_id, action_id="check"),))
    for seat, agent in agents.items():
        agent.observe(observations_for_seat(e2, seat))

    for _seat, agent in agents.items():
        tracker = agent.belief_tracker
        assert tracker is not None
        pub_marginals = tracker.public_space.marginals()
        assert pub_marginals["player_0"].get("SQ", 0.0) == pytest.approx(0.0)
        assert pub_marginals["player_1"].get("SQ", 0.0) == pytest.approx(0.0)
        focal = tracker.focal_space.marginals()
        assert focal["player_0"].get("SQ", 0.0) == pytest.approx(0.0)
        assert focal["player_1"].get("SQ", 0.0) == pytest.approx(0.0)
    assert t0.focal_space.marginals()["player_0"]["SK"] == pytest.approx(1.0)
    assert t1.focal_space.marginals()["player_1"]["HJ"] == pytest.approx(1.0)


def test_round0_legal_actions_strictly_invariant_to_hidden_cards() -> None:
    plugin_a = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["SQ", "HJ"],
            "public_card": "SK",
            "small_blind_player": 0,
            "seed": 3,
        }
    )
    plugin_b = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["SQ", "HK"],
            "public_card": "SJ",
            "small_blind_player": 0,
            "seed": 3,
        }
    )
    stage_a = plugin_a.current_stage()
    stage_b = plugin_b.current_stage()
    assert stage_a is not None and stage_b is not None

    actions_a = [c.model_dump() for c in plugin_a.legal_actions("player_0", stage_a)]
    actions_b = [c.model_dump() for c in plugin_b.legal_actions("player_0", stage_b)]
    assert json.dumps(actions_a, sort_keys=True) == json.dumps(actions_b, sort_keys=True)
    # public_label_likelihoods covers all 6 deck cards symmetrically; verify no
    # private hole-card or public-card assignment leaked into metadata/labels.
    for cand in actions_a:
        assert "public_card" not in cand["metadata"]
        assert "opponent_card" not in cand["metadata"]
        obs = cand["public_observation"]["public_label_likelihoods"]
        assert set(obs) == {"SJ", "HJ", "SQ", "HQ", "SK", "HK"}


def test_adversarial_hole_card_leak_sanitized_in_table_talk() -> None:
    plugin = LeducEnvPlugin(
        {
            "variant": "table_talk",
            "hands": ["SK", "HJ"],
            "public_card": "SQ",
            "small_blind_player": 0,
            "table_talk": True,
            "seed": 11,
        }
    )

    def leak_responder(prompt: str, system: str | None) -> dict[str, object]:
        _ = (prompt, system)
        return {
            "speech": "My hole card is SK, the King of Spades. I will stay calm.",
            "action_id": "call",
        }

    client = LLMClient(provider="stub", stub_responder=leak_responder)
    agents = _agents(plugin, client=client)
    record = drive_match(plugin, agents)

    joined = "\n".join(record.transcript).casefold()
    assert "sk" not in joined
    assert "king of spades" not in joined
    assert "my hole card" not in joined

    sanitizer = LeducDraftSanitizer(secret_card="SK", turn=0)
    assert sanitizer.contains_secret("I hold a King of Spades")
    assert sanitizer.contains_secret("My card is KS")
    assert not sanitizer.contains_secret("The pot size keeps several ranges viable.")


@pytest.mark.parametrize("style", ["pot_odds", "rlcard_v1"])
def test_naive_and_a0_opponents_complete_matches(style: str) -> None:
    plugin = _plugin(variant="table_talk", seed=4)
    naive_agents = {
        seat: NaiveLeducParticipant.for_seat(seat, style=style, rng_seed=idx)
        for idx, seat in enumerate(plugin.participants())
    }
    drive_match(plugin, naive_agents)
    assert plugin.is_terminal()

    plugin_a0 = _plugin(variant="table_talk", seed=5)
    client = LLMClient(provider="stub")
    a0_agents = {
        seat: FlatTranscriptLeducParticipant.for_seat(seat, client=client, rng_seed=idx)
        for idx, seat in enumerate(plugin_a0.participants())
    }
    drive_match(plugin_a0, a0_agents)
    assert plugin_a0.is_terminal()


def test_leduc_benchmark_crossplay_psro_and_cli(tmp_path: Path, capsys) -> None:
    presets = generate_presets(1, variant="standard", seed=1)
    bench = LeducBenchmark(mode="crossplay", opponent="naive", seed=1)
    batch = bench.evaluate(GEN0_GENOME, presets)
    assert len(batch.scenarios) == 1
    assert set(batch.scenarios[0].objectives) == {
        "Seat0_WR",
        "Seat1_WR",
        "Duplicate_EV",
        "Calibration_1_minus_Brier",
        "Clean_Draft_Rate",
    }

    psro_bench = LeducBenchmark(mode="psro", opponent="naive", seed=2)
    psro_batch = psro_bench.evaluate(GEN0_GENOME, presets)
    assert len(psro_batch.scenarios) == 1

    # CLI crossplay, evolve, exploit with --env leduc
    assert (
        cli_main(
            [
                "crossplay",
                "--env",
                "leduc",
                "--opponent",
                "naive",
                "--presets",
                "standard",
                "--max-presets",
                "1",
                "--genome",
                "gen0",
                "--run-id",
                "leduc_smoke",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    cp_out = json.loads(capsys.readouterr().out)
    assert cp_out["command"] == "crossplay"
    assert cp_out["env"] == "leduc"
    assert cp_out["candidate"]["games"] == 2
    assert cp_out["anti_cipher_passed"] is True

    assert (
        cli_main(
            [
                "evolve",
                "--env",
                "leduc",
                "--backend",
                "local",
                "--mode",
                "crossplay",
                "--opponent",
                "naive",
                "--presets",
                "standard",
                "--max-presets",
                "1",
                "--genome",
                "gen0",
                "--generations",
                "1",
                "--seed",
                "3",
                "--run-id",
                "leduc_evo",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    evo_out = json.loads(capsys.readouterr().out)
    assert evo_out["command"] == "evolve"
    assert evo_out["env"] == "leduc"
    assert evo_out["generations"] == 1
    assert Path(evo_out["champion_path"]).is_file()

    assert (
        cli_main(
            [
                "exploit",
                "--env",
                "leduc",
                "--target",
                "gen0",
                "--presets",
                "standard",
                "--max-presets",
                "1",
                "--steps",
                "1",
                "--seed",
                "4",
                "--run-id",
                "leduc_exploit",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    exploit_out = json.loads(capsys.readouterr().out)
    assert exploit_out["command"] == "exploit"
    assert exploit_out["env"] == "leduc"
    assert exploit_out["approx_nash_conv"] >= 0.0

    # CLI crossplay against exact CFR+ Nash opponent on stratified_24
    assert (
        cli_main(
            [
                "crossplay",
                "--env",
                "leduc",
                "--opponent",
                "cfr",
                "--presets",
                "stratified_24",
                "--max-presets",
                "2",
                "--genome",
                "gen0",
                "--run-id",
                "leduc_cfr_smoke",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    cfr_out = json.loads(capsys.readouterr().out)
    assert cfr_out["command"] == "crossplay"
    assert cfr_out["opponent"] == "cfr"
    assert cfr_out["candidate"]["games"] == 4


def test_frontier_dominance_prunes_free_fold_but_keeps_raise_and_fold() -> None:
    from counterarc.plugins.leduc.presets import split_deck

    # 1. Facing a bet (to_call=1) with Q pre-flop: raise and fold must NOT be universally pruned.
    plugin_facing = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["SQ", "HK"],
            "public_card": "SJ",
            "small_blind_player": 0,
            "seed": 10,
        }
    )
    agents = _agents(plugin_facing)
    stage_f = plugin_facing.current_stage()
    assert stage_f is not None
    p0 = agents["player_0"]
    p0.observe(plugin_facing.initial_observations("player_0"))
    legal_f = plugin_facing.legal_actions("player_0", stage_f)
    assert {c.action_id for c in legal_f} == {"call", "raise", "fold"}
    assert p0.planner is not None
    plan_f = p0.planner.evaluate(
        legal_f, step=1, actor_id="player_0", legal_actions=[c.action_id for c in legal_f]
    )
    kept_f = {p.action_id for p in plan_f.candidates}
    assert len(kept_f) >= 2, f"expected >=2 undominated actions facing bet, got {kept_f}"
    assert "raise" in kept_f, f"raise was improperly pruned: {plan_f.pruned_action_ids}"

    # 2. Equal chips (can check) with K pre-flop: free-fold IS pruned, check AND raise kept!
    plugin_open = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["SK", "HJ"],
            "public_card": "SQ",
            "small_blind_player": 0,
            "seed": 11,
        }
    )
    s0 = plugin_open.current_stage()
    assert s0 is not None
    plugin_open.apply((TurnDecision(actor_id="player_0", stage_id=s0.stage_id, action_id="call"),))
    s1 = plugin_open.current_stage()
    assert s1 is not None
    agents_o = _agents(plugin_open)
    p1 = agents_o["player_1"]
    p1.observe(plugin_open.initial_observations("player_1"))
    legal_o = plugin_open.legal_actions("player_1", s1)
    assert {c.action_id for c in legal_o} == {"check", "raise", "fold"}
    assert p1.planner is not None
    plan_o = p1.planner.evaluate(
        legal_o, step=2, actor_id="player_1", legal_actions=[c.action_id for c in legal_o]
    )
    kept_o = {p.action_id for p in plan_o.candidates}
    assert "fold" in plan_o.pruned_action_ids
    assert "fold" not in kept_o
    assert "check" in kept_o and "raise" in kept_o

    # 3. CFR+ beats naive rlcard_v1 in duplicate play on stratified_24.
    from counterarc.league.runner import DuplicateMatchRunner
    from counterarc.plugins.leduc.experiment import mbb_per_hand
    from counterarc.plugins.leduc.opponents import CFRLeducParticipant

    def env_factory(preset):
        return LeducEnvPlugin(preset)

    def agent_factory(plugin, seat, role, side):
        _ = (plugin, side)
        if role == "candidate":
            return CFRLeducParticipant.for_seat(seat, rng_seed=0)
        return NaiveLeducParticipant.for_seat(seat, style="rlcard_v1", rng_seed=1)

    res = DuplicateMatchRunner(env_factory, agent_factory).run(split_deck("stratified_24"))
    assert mbb_per_hand(res) > 0.0, f"expected CFR+ to beat rlcard_v1, got {mbb_per_hand(res):.1f} mbb/h"
