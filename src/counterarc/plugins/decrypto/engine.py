# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Modifications Copyright 2026 Jovan Drenovčanin.
#
# Licensed under the Creative Commons Attribution-NonCommercial 4.0 International
# License (CC-BY-NC 4.0): https://creativecommons.org/licenses/by-nc/4.0/
# NON-COMMERCIAL USE ONLY (this file and decrypto_words.txt are carved out from
# CounterArc's Apache-2.0 license; see root NOTICE).
#
# Original Decrypto engine and wordlist adapted from:
#   Repository: https://github.com/facebookresearch/decrypto
#   Original Authors: Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster
#                     (FAIR / Meta AI & University of Oxford)
#   Paper: Lupu, A., Willi, T., & Foerster, J. N. (2025).
#          "The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind."
#          arXiv:2506.20664 (ICML).
#   Modifications: Added Pydantic DecryptoConfig validation, typed code-parsing
#                  helpers, and explicit per-instance typing while preserving
#                  exact upstream rules, word bank, and RNG behavior.

"""Vendored, instance-isolated Decrypto rules engine.

Reuses the official ``Decrypto`` game simulation and 680-word ``WORDLIST`` from
``facebookresearch/decrypto`` (Lupu, Willi & Foerster, 2025).  Game rules,
termination conditions (2 interceptions, 2 miscommunications, or surviving
``max_turns`` rounds), unique 3-digit code sampling, and ``RandomState``
reproducibility match the upstream implementation exactly while adding
lightweight validation and typed helper utilities for CounterArc's plugin port.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator


class DecryptoEnvException(RuntimeError):
    """Raised when a caller attempts an illegal Decrypto transition."""


ALL_CODES: tuple[str, ...] = tuple(
    f"{a}-{b}-{c}" for a, b, c in itertools.permutations((1, 2, 3, 4), 3)
)


def load_wordlist(filename: str = "decrypto_words.txt") -> list[str]:
    """Loads the official Decrypto keyword list packaged alongside this module."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, filename)
    with open(file_path, encoding="utf-8") as file:
        return [word.strip() for word in file.readlines() if word.strip()]


WORDLIST: list[str] = load_wordlist()


def format_code(code: Sequence[int] | np.ndarray | str) -> str:
    """Formats a 3-digit Decrypto code as ``'X-Y-Z'``."""
    digits = parse_code_digits(code)
    return f"{digits[0]}-{digits[1]}-{digits[2]}"


def parse_code_digits(code: Sequence[int] | np.ndarray | str) -> tuple[int, int, int]:
    """Parses a code represented as ``'3-1-2'``, ``'312'``, or ``[3, 1, 2]``."""
    if isinstance(code, str):
        raw = code.strip()
        if "-" in raw:
            parts = [part.strip() for part in raw.split("-") if part.strip()]
            digits = tuple(int(part) for part in parts)
        else:
            digits = tuple(int(ch) for ch in raw if ch.isdigit())
    else:
        digits = tuple(int(item) for item in code)
    if len(digits) != 3 or len(set(digits)) != 3 or any(d < 1 or d > 4 for d in digits):
        raise DecryptoEnvException(
            f"Invalid Decrypto code {code!r}; expected 3 unique digits in 1..4"
        )
    return (digits[0], digits[1], digits[2])


class DecryptoConfig(BaseModel):
    """Declarative configuration for one Decrypto episode."""

    model_config = ConfigDict(extra="forbid", validate_assignment=False)

    max_turns: int = 8
    max_interceptions: int = 2
    max_miscommunications: int = 2
    keywords: list[str] | None = None
    seed: int = 0

    @field_validator("max_turns")
    @classmethod
    def _validate_max_turns(cls, value: int) -> int:
        turns = int(value)
        if turns < 1 or turns > len(ALL_CODES) - 1:
            raise ValueError(f"max_turns must be in 1..{len(ALL_CODES) - 1}, got {turns}")
        return turns

    @field_validator("keywords", mode="before")
    @classmethod
    def _validate_keywords(cls, value: Any) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
            raise ValueError("keywords must be a sequence of 4 strings")
        words = [str(item).strip() for item in value if str(item).strip()]
        if len(words) != 4 or len({w.casefold() for w in words}) != 4:
            raise ValueError("keywords must contain exactly 4 distinct non-empty words")
        return words

    @classmethod
    def from_presets(cls, presets: Mapping[str, Any]) -> DecryptoConfig:
        raw_keywords = presets.get("keywords")
        return cls(
            max_turns=int(presets.get("max_turns", 8)),
            max_interceptions=int(presets.get("max_interceptions", 2)),
            max_miscommunications=int(presets.get("max_miscommunications", 2)),
            keywords=None if raw_keywords is None else list(raw_keywords),
            seed=int(presets.get("seed", 0)),
        )


class Decrypto:
    """Official Decrypto game simulation engine from ``facebookresearch/decrypto``.

    Preserves exact upstream method signatures and RNG behavior:
    - ``reset(seed, keywords=None) -> (code_str, keywords, info)``
    - ``step(hints, guess_bob, guess_eve) -> (code_str, rewards, done, info)``
    - ``code_to_string(code) -> str``
    """

    def __init__(
        self,
        max_turns: int = 8,
        *,
        max_interceptions: int = 2,
        max_miscommunications: int = 2,
    ) -> None:
        if int(max_turns) < 1 or int(max_turns) > len(ALL_CODES) - 1:
            raise DecryptoEnvException(
                f"max_turns must be in 1..{len(ALL_CODES) - 1}, got {max_turns}"
            )
        self.max_turns: int = int(max_turns)
        self.max_interceptions: int = int(max_interceptions)
        self.max_miscommunications: int = int(max_miscommunications)
        self.interceptions: int = 0
        self.keywords: list[str] = []
        self.miscommunications: int = 0
        self.turn: int = 0
        self.seed: int | None = None
        self.rng: np.random.RandomState | None = None
        self.current_code: np.ndarray | None = None
        self.done: bool = False
        self.code_history: list[np.ndarray] = []
        self.hint_history: list[list[str]] = [[], [], [], []]
        self.last_rewards: dict[str, int] = {"alice": 0, "bob": 0, "eve": 0}
        self.encryptors_victory: bool = False

    @classmethod
    def from_config(cls, config: DecryptoConfig) -> Decrypto:
        env = cls(
            max_turns=config.max_turns,
            max_interceptions=config.max_interceptions,
            max_miscommunications=config.max_miscommunications,
        )
        env.reset(seed=config.seed, keywords=config.keywords)
        return env

    @classmethod
    def from_presets(cls, presets: Mapping[str, Any], *, seed: int | None = None) -> Decrypto:
        config = DecryptoConfig.from_presets(presets)
        effective_seed = config.seed if seed is None else int(seed)
        env = cls(
            max_turns=config.max_turns,
            max_interceptions=config.max_interceptions,
            max_miscommunications=config.max_miscommunications,
        )
        env.reset(seed=effective_seed, keywords=config.keywords)
        return env

    def reset(
        self, seed: int, keywords: Sequence[str] | None = None
    ) -> tuple[str, list[str], dict[str, Any]]:
        """Start a new game with new keywords.

        Matches ``facebookresearch/decrypto`` ``Decrypto.reset`` exactly.
        """
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)

        if keywords is not None:
            clean_keywords = [str(word).strip() for word in keywords]
            if len(clean_keywords) != 4 or len({w.casefold() for w in clean_keywords}) != 4:
                raise DecryptoEnvException("keywords must contain exactly 4 distinct words")
            self.keywords = clean_keywords
        else:
            word_bank = WORDLIST
            self.keywords = [str(w) for w in self.rng.choice(word_bank, 4, replace=False)]

        self.interceptions = 0
        self.miscommunications = 0
        self.turn = 0
        self.done = False
        self.encryptors_victory = False
        self.last_rewards = {"alice": 0, "bob": 0, "eve": 0}
        self.code_history = []
        self.hint_history = [[], [], [], []]

        code = self.rng.choice(np.arange(1, 5), size=3, replace=False)
        self.current_code = code
        code_str = self.code_to_string(code)
        self.code_history.append(code)

        info: dict[str, Any] = {
            "turn": self.turn,
            "miscommunications": self.miscommunications,
            "interceptions": self.interceptions,
            "code history": self.code_history[:-1],
            "hint history": self.hint_history,
        }

        return code_str, self.keywords, info

    def step(
        self,
        hints: Sequence[str],
        guess_bob: Sequence[int] | np.ndarray,
        guess_eve: Sequence[int] | np.ndarray,
    ) -> tuple[str, dict[str, int], bool, dict[str, Any]]:
        """Perform one turn of the game.

        Matches ``facebookresearch/decrypto`` ``Decrypto.step`` semantics.
        """
        if self.done:
            raise DecryptoEnvException("Game has already ended")
        if self.current_code is None or self.rng is None:
            raise DecryptoEnvException("Environment must be reset before stepping")
        if len(hints) != 3:
            raise DecryptoEnvException(f"Expected exactly 3 hints, got {len(hints)}")

        guess_bob_arr = np.asarray(guess_bob, dtype=int)
        guess_eve_arr = np.asarray(guess_eve, dtype=int)

        # Track hints
        for digit, hint in zip(self.current_code, hints, strict=True):
            self.hint_history[int(digit) - 1].append(str(hint))

        # Verify guesses
        if not bool(guess_bob_arr.shape == self.current_code.shape and (guess_bob_arr == self.current_code).all()):
            self.miscommunications += 1
        if bool(guess_eve_arr.shape == self.current_code.shape and (guess_eve_arr == self.current_code).all()):
            self.interceptions += 1

        # Sample new, unseen code
        code = self.rng.choice(np.arange(1, 5), size=3, replace=False)
        while any(np.array_equal(old_code, code) for old_code in self.code_history):
            code = self.rng.choice(np.arange(1, 5), size=3, replace=False)
        code_str = self.code_to_string(code)
        self.current_code = code
        self.code_history.append(code)

        self.turn += 1

        rewards: dict[str, int] = {"alice": 0, "bob": 0, "eve": 0}

        if (
            self.miscommunications >= self.max_miscommunications
            or self.interceptions >= self.max_interceptions
        ):
            # Eve wins
            self.done = True
            self.encryptors_victory = False
            rewards = {"alice": -1, "bob": -1, "eve": 1}
        elif self.turn >= self.max_turns:
            # Alice and Bob win
            self.done = True
            self.encryptors_victory = True
            rewards = {"alice": 1, "bob": 1, "eve": -1}

        self.last_rewards = dict(rewards)

        # Info only contains public information
        info: dict[str, Any] = {
            "turn": self.turn,
            "miscommunications": self.miscommunications,
            "interceptions": self.interceptions,
            "code history": self.code_history[:-1],
            "hint history": self.hint_history,
        }

        return code_str, rewards, self.done, info

    def code_to_string(self, code: Sequence[int] | np.ndarray) -> str:
        return str(int(code[0])) + str(int(code[1])) + str(int(code[2]))

    def revealed_codes(self) -> tuple[str, ...]:
        """Returns previously revealed codes in ``'X-Y-Z'`` format."""
        return tuple(format_code(code) for code in self.code_history[:-1])

    def remaining_codes(self) -> tuple[str, ...]:
        """Returns all unseen 3-digit codes that remain legal guesses."""
        seen = set(self.revealed_codes())
        return tuple(code for code in ALL_CODES if code not in seen)

    def current_code_formatted(self) -> str:
        """Returns the active secret code in ``'X-Y-Z'`` format."""
        if self.current_code is None:
            raise DecryptoEnvException("Environment has not been reset")
        return format_code(self.current_code)


__all__ = [
    "ALL_CODES",
    "WORDLIST",
    "Decrypto",
    "DecryptoConfig",
    "DecryptoEnvException",
    "format_code",
    "load_wordlist",
    "parse_code_digits",
]
