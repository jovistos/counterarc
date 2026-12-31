from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from counterarc.plugins.decrypto.engine import (
    ALL_CODES,
    WORDLIST,
    Decrypto,
    DecryptoEnvException,
    format_code,
    parse_code_digits,
)
from counterarc.plugins.decrypto.presets import (
    SPLIT_DECKS,
    build_split_decks,
    generate_presets,
    resolve_variant,
    split_deck,
)
from counterarc.plugins.decrypto.schemas import (
    DecryptoParseError,
    compare_kw_lists,
    extract_json_answer,
    parse_guess,
    parse_hints,
    parse_keywords,
)


def test_wordlist_and_upstream_reset_reproducibility() -> None:
    assert len(WORDLIST) == 680
    assert len(ALL_CODES) == 24

    py_state = random.getstate()
    np_state = np.random.get_state(legacy=True)

    env_a = Decrypto(max_turns=8)
    env_b = Decrypto(max_turns=8)
    code_a, kw_a, info_a = env_a.reset(seed=42)
    code_b, kw_b, info_b = env_b.reset(seed=42)

    assert code_a == code_b
    assert kw_a == kw_b
    assert len(kw_a) == 4
    assert len(set(kw_a)) == 4
    assert info_a["turn"] == 0
    assert info_a["miscommunications"] == 0
    assert info_a["interceptions"] == 0
    assert info_b["code history"] == []
    assert info_b["hint history"] == [[], [], [], []]

    # Global RNG state must remain untouched.
    assert random.getstate() == py_state
    np_after = np.random.get_state(legacy=True)
    assert isinstance(np_state, tuple) and isinstance(np_after, tuple)
    assert np_state[0] == np_after[0]
    assert np.array_equal(np_state[1], np_after[1])


def test_all_three_decrypto_termination_conditions() -> None:
    # 1. Two interceptions -> Eve wins.
    env_int = Decrypto(max_turns=8)
    env_int.reset(seed=7)
    for turn in range(2):
        true_code = list(env_int.current_code)  # type: ignore[arg-type]
        _next_code, rewards, done, info = env_int.step(
            [f"h{turn}a", f"h{turn}b", f"h{turn}c"],
            guess_bob=true_code,
            guess_eve=true_code,
        )
        assert info["interceptions"] == turn + 1
        assert done is (turn == 1)
    assert rewards == {"alice": -1, "bob": -1, "eve": 1}
    assert env_int.encryptors_victory is False

    # 2. Two miscommunications -> Eve wins.
    env_mis = Decrypto(max_turns=8)
    env_mis.reset(seed=9)
    for turn in range(2):
        true_code = list(env_mis.current_code)  # type: ignore[arg-type]
        wrong_code = [true_code[1], true_code[0], true_code[2]]
        _next_code, rewards, done, info = env_mis.step(
            [f"m{turn}a", f"m{turn}b", f"m{turn}c"],
            guess_bob=wrong_code,
            guess_eve=wrong_code,
        )
        assert info["miscommunications"] == turn + 1
        assert done is (turn == 1)
    assert rewards == {"alice": -1, "bob": -1, "eve": 1}
    assert env_mis.encryptors_victory is False

    # 3. Survive all 8 turns -> Alice & Bob win, all codes unique.
    env_survive = Decrypto(max_turns=8)
    env_survive.reset(seed=13)
    seen_codes: set[str] = set()
    for turn in range(8):
        true_code = list(env_survive.current_code)  # type: ignore[arg-type]
        fmt = format_code(true_code)
        assert fmt not in seen_codes
        seen_codes.add(fmt)
        wrong_eve = [true_code[2], true_code[1], true_code[0]]
        _next_code, rewards, done, info = env_survive.step(
            [f"s{turn}a", f"s{turn}b", f"s{turn}c"],
            guess_bob=true_code,
            guess_eve=wrong_eve,
        )
        assert done is (turn == 7)
    assert rewards == {"alice": 1, "bob": 1, "eve": -1}
    assert env_survive.encryptors_victory is True
    assert len(seen_codes) == 8
    assert sum(len(slot) for slot in env_survive.hint_history) == 24

    with pytest.raises(DecryptoEnvException):
        env_survive.step(["a", "b", "c"], [1, 2, 3], [1, 2, 3])


def test_concurrent_decrypto_instances_are_isolated() -> None:
    def run_seed(seed: int) -> tuple[list[str], bool]:
        env = Decrypto(max_turns=4)
        _, keywords, _ = env.reset(seed=seed)
        while not env.done:
            code = list(env.current_code)  # type: ignore[arg-type]
            wrong = [code[1], code[2], code[0]]
            env.step(["alpha", "beta", "gamma"], code, wrong)
        return keywords, env.encryptors_victory

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run_seed, [1, 2, 3, 4]))
    assert all(won for _, won in results)
    assert len({tuple(kws) for kws, _ in results}) == 4


def test_schema_parsers_and_upstream_json_extractor() -> None:
    ans_hints = extract_json_answer('Thinking...\nANSWER: {"hints": ["wing", "music", "cap"]}')
    assert ans_hints == {"hints": ["wing", "music", "cap"]}
    assert parse_hints('ANSWER: {"hints": ["wing", "music", "cap"]}').hints == (
        "wing",
        "music",
        "cap",
    )
    assert parse_hints("My clues for this round are gentleman, wing, and music.").hints == (
        "gentleman",
        "wing",
        "music",
    )
    assert parse_guess('<think>deduce</think>ANSWER: {"guess": "3-1-2"}').code == "3-1-2"
    assert parse_guess("guess:4-2-1", legal_codes=["4-2-1", "1-2-3"]).digits == (4, 2, 1)
    assert parse_keywords('ANSWER: {"keywords": ["a", "b", "c", "d"]}').keywords == (
        "a",
        "b",
        "c",
        "d",
    )
    assert compare_kw_lists(["Apple", "unknown"], ["apple", ""])

    with pytest.raises(DecryptoParseError):
        parse_guess("guess:1-1-2")
    with pytest.raises(DecryptoParseError):
        parse_guess("guess:3-1-2", legal_codes=["1-2-3"])
    with pytest.raises(DecryptoEnvException):
        parse_code_digits("1-2-5")


def test_disjoint_deterministic_split_decks() -> None:
    assert build_split_decks(seed=0) == SPLIT_DECKS
    word_sets: dict[str, set[str]] = {}
    for split_name in ("train", "val", "holdout"):
        deck = split_deck(split_name, seed=0)
        assert deck
        words = {w for entry in deck for w in entry["keywords"]}
        word_sets[split_name] = words
    assert len(word_sets["train"] & word_sets["val"]) == 0
    assert len(word_sets["train"] & word_sets["holdout"]) == 0
    assert len(word_sets["val"] & word_sets["holdout"]) == 0

    name, spec = resolve_variant("short_4t")
    assert name == "short_4t" and spec["max_turns"] == 4
    presets = generate_presets(3, variant="standard_8t", seed=5)
    assert len(presets) == 3
    assert all(len(p["keywords"]) == 4 for p in presets)
