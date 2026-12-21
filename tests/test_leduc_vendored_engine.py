from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from pydantic import ValidationError

from counterarc.plugins.leduc.engine import (
    ACTIONS,
    CARD2INDEX,
    LEDUC_DECK_CODES,
    Card,
    LeducConfig,
    LeducEnvException,
    LeducholdemGame,
    rank2int,
)
from counterarc.plugins.leduc.presets import (
    ALL_CANONICAL_DEALS,
    SPLIT_DECKS,
    build_split_decks,
    generate_presets,
    resolve_variant,
    split_deck,
)
from counterarc.plugins.leduc.schemas import (
    LeducParseError,
    extract_json_action,
    parse_action,
)


def test_deck_card2index_and_rng_isolation() -> None:
    assert len(LEDUC_DECK_CODES) == 6
    assert len(set(LEDUC_DECK_CODES)) == 6
    assert set(CARD2INDEX) == set(LEDUC_DECK_CODES)
    assert ACTIONS == ("call", "raise", "fold", "check")
    assert rank2int("J") == 11
    assert rank2int("Q") == 12
    assert rank2int("K") == 13
    assert rank2int("A") == 14
    assert rank2int("T") == 10
    assert rank2int("") == -1

    card = Card.from_index("SK")
    assert card.get_index() == "SK"
    assert str(card) == "KS"
    assert card.display_name() == "King of Spades"
    assert Card.from_index("KS") == card

    py_state = random.getstate()
    np_state = np.random.get_state()

    g1 = LeducholdemGame(seed=42)
    g2 = LeducholdemGame(seed=42)
    s1, p1 = g1.init_game()
    s2, p2 = g2.init_game()

    assert p1 == p2
    assert s1 == s2
    assert g1.get_perfect_information() == g2.get_perfect_information()

    # Global RNG state must remain untouched.
    assert random.getstate() == py_state
    np_after = np.random.get_state()
    assert np_state[0] == np_after[0]
    assert np.array_equal(np_state[1], np_after[1])


def test_rlcard_betting_rules_blinds_raises_and_legal_actions() -> None:
    game = LeducholdemGame(allow_step_back=True, seed=0)
    state, cur = game.init_game(
        hands=["SJ", "HK"], public_card="SQ", small_blind_player=0
    )
    assert cur == 0
    assert state["all_chips"] == [1, 2]
    assert state["my_chips"] == 1
    assert state["public_card"] is None
    # Behind in chips -> cannot check, can call/raise/fold.
    assert set(game.get_legal_actions()) == {"call", "raise", "fold"}

    # Round 0: raise (add 1 to call + 2 raise = 3, p0 at 4 chips)
    _, cur = game.step("raise")
    assert cur == 1
    assert game.players[0].in_chips == 4
    assert game.round is not None and game.round.have_raised == 1
    assert set(game.get_legal_actions()) == {"call", "raise", "fold"}

    # Round 0: second raise hits allowed_raise_num=2 cap (p1 at 6 chips)
    _, cur = game.step("raise")
    assert cur == 0
    assert game.players[1].in_chips == 6
    assert "raise" not in game.get_legal_actions()
    assert set(game.get_legal_actions()) == {"call", "fold"}

    # Round 0: p0 calls -> round 1 starts, public card dealt, raise amount doubled to 4
    state, cur = game.step("call")
    assert game.round_counter == 1
    assert game.public_card is not None and game.public_card.get_index() == "SQ"
    assert game.round.raise_amount == 4
    assert game.players[0].in_chips == 6
    assert game.players[1].in_chips == 6
    # Equal chips -> cannot call, can check/raise/fold
    assert set(state["legal_actions"]) == {"raise", "fold", "check"}

    # Illegal action raises LeducEnvException
    with pytest.raises(LeducEnvException):
        game.step("call")

    # Round 1: cur is p1 (big blind acts first after p0 called); p1 raises by 4 (to 10 chips), p0 calls -> showdown
    assert cur == 1
    game.step("raise")
    assert game.players[1].in_chips == 10
    game.step("call")
    assert game.players[0].in_chips == 10
    assert game.is_over()
    # K beats J with Q on board
    chips = game.get_chips_payoffs()
    bb = game.get_payoffs()
    assert chips == [-10.0, 10.0]
    assert np.allclose(bb, [-5.0, 5.0])
    assert sum(bb) == 0.0

    # Stepping after game over raises
    with pytest.raises(LeducEnvException):
        game.step("check")


def test_all_termination_and_payoff_paths() -> None:
    # 1. Round-0 fold without public card
    g_fold0 = LeducholdemGame(seed=1)
    g_fold0.init_game(hands=["SJ", "HK"], public_card="SQ", small_blind_player=0)
    g_fold0.step("fold")
    assert g_fold0.is_over()
    assert g_fold0.public_card is None
    assert g_fold0.get_chips_payoffs() == [-1.0, 1.0]
    assert np.allclose(g_fold0.get_payoffs(), [-0.5, 0.5])

    # 2. Round-1 fold
    g_fold1 = LeducholdemGame(seed=2)
    g_fold1.init_game(hands=["SJ", "HK"], public_card="SQ", small_blind_player=0)
    g_fold1.step("call")
    g_fold1.step("check")
    assert g_fold1.round_counter == 1
    g_fold1.step("raise")  # p0 bets 4 (total 6)
    g_fold1.step("fold")   # p1 folds (loses 2)
    assert g_fold1.is_over()
    assert g_fold1.get_chips_payoffs() == [2.0, -2.0]
    assert np.allclose(g_fold1.get_payoffs(), [1.0, -1.0])

    # 3. Pair with public card beats higher rank (J+J beats K)
    g_pair = LeducholdemGame(seed=3)
    g_pair.init_game(hands=["SJ", "SK"], public_card="HJ", small_blind_player=0)
    g_pair.step("call")
    g_pair.step("check")
    g_pair.step("check")
    g_pair.step("check")
    assert g_pair.is_over()
    assert g_pair.get_chips_payoffs() == [2.0, -2.0]
    assert np.allclose(g_pair.get_payoffs(), [1.0, -1.0])

    # 4. Same-rank tie splits pot
    g_tie = LeducholdemGame(seed=4)
    g_tie.init_game(hands=["SQ", "HQ"], public_card="SK", small_blind_player=0)
    g_tie.step("call")
    g_tie.step("check")
    g_tie.step("check")
    g_tie.step("check")
    assert g_tie.is_over()
    assert g_tie.get_chips_payoffs() == [0.0, 0.0]
    assert np.allclose(g_tie.get_payoffs(), [0.0, 0.0])


def test_step_back_restores_state_across_round_transition() -> None:
    game = LeducholdemGame(allow_step_back=True, seed=5)
    game.init_game(hands=["SQ", "HK"], public_card="SJ", small_blind_player=0)
    game.step("call")
    snap_before_r1 = game.get_perfect_information()
    assert snap_before_r1["current_round"] == 0
    assert snap_before_r1["public_card"] is None

    game.step("check")
    assert game.round_counter == 1
    assert game.public_card is not None and game.public_card.get_index() == "SJ"
    assert game.round is not None and game.round.raise_amount == 4

    assert game.step_back() is True
    assert game.round_counter == 0
    assert game.public_card is None
    assert game.round is not None and game.round.raise_amount == 2
    assert game.get_perfect_information() == snap_before_r1


def test_encode_obs_and_concurrent_isolation() -> None:
    game = LeducholdemGame(seed=7)
    game.init_game(hands=["SK", "HJ"], public_card="SQ", small_blind_player=0)
    obs0 = game.encode_obs(0)
    assert obs0.shape == (36,)
    assert obs0[CARD2INDEX["SK"]] == 1.0
    assert obs0[3:6].sum() == 0.0  # public card not dealt yet
    assert obs0[1 + 6] == 1.0  # my_chips = 1
    assert obs0[2 + 21] == 1.0  # opp_chips = 2

    def run_seed(seed: int) -> tuple[float, float]:
        g = LeducholdemGame(seed=seed)
        g.init_game()
        while not g.is_over():
            legal = g.get_legal_actions()
            g.step("call" if "call" in legal else "check")
        payoffs = g.get_payoffs()
        return float(payoffs[0]), float(payoffs[1])

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run_seed, [10, 11, 12, 13]))
    assert all(p0 + p1 == 0.0 for p0, p1 in results)


def test_schema_parsers_and_config_validation() -> None:
    assert extract_json_action('Thinking...\nANSWER: {"action_id": "raise"}') == "raise"
    assert parse_action('{"action": "bet"}', legal_actions=["raise", "call", "fold"]).action == "raise"
    assert parse_action("<think>hmm</think>I choose check.", legal_actions=["check", "raise"]).action == "check"

    with pytest.raises(LeducParseError):
        parse_action("call", legal_actions=["check", "raise", "fold"])
    with pytest.raises(LeducParseError):
        parse_action("not a poker move")

    with pytest.raises(ValidationError):
        LeducConfig(hands=["SK", "SK"])


def test_disjoint_deterministic_split_decks() -> None:
    assert len(ALL_CANONICAL_DEALS) == 240
    assert build_split_decks(seed=0) == SPLIT_DECKS
    deal_sets: dict[str, set[tuple[str, str, str, int]]] = {}
    for split_name in ("train", "val", "holdout"):
        deck = split_deck(split_name, seed=0)
        assert deck
        deal_sets[split_name] = {
            (d["hands"][0], d["hands"][1], d["public_card"], int(d["small_blind_player"]))
            for d in deck
        }
    assert len(deal_sets["train"] & deal_sets["val"]) == 0
    assert len(deal_sets["train"] & deal_sets["holdout"]) == 0
    assert len(deal_sets["val"] & deal_sets["holdout"]) == 0

    name, spec = resolve_variant("deep_raises")
    assert name == "deep_raises" and spec["allowed_raise_num"] == 3
    presets = generate_presets(4, variant="table_talk", seed=5)
    assert len(presets) == 4
    assert all(p["table_talk"] is True for p in presets)

    s24 = split_deck("stratified_24")
    assert len(s24) == 24
    triples = {(d["hands"][0][1], d["hands"][1][1], d["public_card"][1]) for d in s24}
    assert len(triples) == 24
    assert len(split_deck("full_240")) == 240


def test_cfr_plus_nash_convergence_and_tree_alignment() -> None:
    from counterarc.plugins.leduc.cfr import (
        exact_policy_nash_conv,
        get_solved_cfr,
        infoset_key_from_game,
    )
    from counterarc.plugins.leduc.opponents import NaiveLeducOpponent

    solver = get_solved_cfr(1, 2, 2, 2, 1200)
    nc = solver.nash_conv()
    assert nc < 0.005, f"expected CFR+ NashConv < 5 mbb/hand, got {nc * 1000:.2f} mbb/hand"

    # Naive RLCard V1 (always raise/call) is heavily exploitable.
    v1 = NaiveLeducOpponent(style="rlcard_v1")

    def v1_policy(infoset_key: str, legal_actions) -> dict[str, float]:
        _ = infoset_key
        chosen = v1.choose_action(legal_actions)
        return {a: 1.0 if a == chosen else 0.0 for a in legal_actions}

    v1_nc = exact_policy_nash_conv(v1_policy)
    assert v1_nc > 0.05, f"expected RLCard V1 NashConv > 50 mbb/hand, got {v1_nc * 1000:.2f}"

    # Verify infoset_key_from_game matches solved solver keys across round transitions.
    game = LeducholdemGame(seed=9)
    game.init_game(hands=["SK", "HQ"], public_card="SJ", small_blind_player=0)
    k0 = infoset_key_from_game(game, 0)
    assert k0 == "SB|K|_|"
    assert sum(solver.action_probs_for_game(game, 0).values()) == pytest.approx(1.0)
    game.step("call")
    k1 = infoset_key_from_game(game, 1)
    assert k1 == "BB|Q|_|c"
    game.step("check")
    k2 = infoset_key_from_game(game, 1)
    assert k2 == "BB|Q|J|c-k"
    assert sum(solver.action_probs_for_game(game, 1).values()) == pytest.approx(1.0)

    # Verify terminal Round-1 call-after-raise showdown payoff matches LeducholdemGame (-4.0 BB).
    from counterarc.plugins.leduc.cfr import _compile_betting_tree, _showdown_payoff_sb

    nodes = _compile_betting_tree(1, 2, 2, 2)
    node = next(n for n in nodes if n.round_actions == (("raise", "call"), ("check", "raise")))
    eq_chips = max(node.sb_chips, node.bb_chips)
    cfr_pay = _showdown_payoff_sb("K", "J", "J", eq_chips, eq_chips, 2.0)
    g2 = LeducholdemGame()
    g2.init_game(hands=["SK", "HJ"], public_card="SJ", small_blind_player=0)
    for act in ("raise", "call", "check", "raise", "call"):
        g2.step(act)
    assert cfr_pay == pytest.approx(float(g2.get_payoffs()[0]))
