# Copyright (c) 2019 DATA Lab at Texas A&M University
# Modifications Copyright 2026 Jovan Drenovčanin (Apache-2.0)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Original Leduc Hold'em engine adapted from:
#   Repository: https://github.com/datamllab/rlcard
#   Commit:     d7d0a957baf4cc7225a50522adb0164bf130a9d0
#   Upstream files:
#     - rlcard/games/leducholdem/game.py       (LeducholdemGame)
#     - rlcard/games/leducholdem/dealer.py     (LeducholdemDealer)
#     - rlcard/games/leducholdem/player.py     (LeducholdemPlayer)
#     - rlcard/games/leducholdem/judger.py     (LeducholdemJudger)
#     - rlcard/games/leducholdem/round.py      (LeducholdemRound)
#     - rlcard/games/leducholdem/card2index.json (CARD2INDEX)
#     - rlcard/games/base.py                   (Card)
#     - rlcard/games/limitholdem/dealer.py     (shuffle, deal_card)
#     - rlcard/games/limitholdem/round.py      (LimitHoldemRound)
#     - rlcard/games/limitholdem/game.py       (LimitHoldemGame helpers)
#     - rlcard/utils/utils.py                  (rank2int)
#   Upstream License: MIT (see datamllab/rlcard LICENSE.md).
#   Papers:
#     - Zha, D., Lai, K.-H., Cao, Y., Huang, S., Wei, R., Guo, J., & Hu, X. (2019).
#       "RLCard: A Toolkit for Reinforcement Learning in Card Games."
#       arXiv:1910.04376.
#     - Southey, F., Bowling, M., Larson, B., Piccione, C., Burch, N.,
#       Billings, D., & Rayner, C. (2005).
#       "Bayes' Bluff: Opponent Modelling in Poker." UAI 2005.

"""Vendored, instance-isolated Leduc Hold'em Poker engine.

Reuses the pure-Python Leduc Hold'em implementation from ``datamllab/rlcard``
(``rlcard/games/leducholdem/``) in a single self-contained module with no
compiled extensions or global RNG mutation.  Exact upstream betting rules
(small blind 1, big blind 2, round-0 raise 2, round-1 raise 4, max 2 raises per
round), 6-card deck (J/Q/K of Spades and Hearts), showdown ranking (pair with
public card > high card, ties split pot), and payoff normalization
(``chips / big_blind``) are preserved while adding typed configuration and
deterministic duplicate-deal helpers for CounterArc's plugin port.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

# From rlcard/games/leducholdem/card2index.json
CARD2INDEX: dict[str, int] = {
    "SJ": 0,
    "SQ": 1,
    "SK": 2,
    "HJ": 0,
    "HQ": 1,
    "HK": 2,
}

LEDUC_DECK_CODES: tuple[str, ...] = ("SJ", "HJ", "SQ", "HQ", "SK", "HK")
ACTIONS: tuple[str, ...] = ("call", "raise", "fold", "check")

_SUIT_NAMES: dict[str, str] = {
    "S": "Spades",
    "H": "Hearts",
    "D": "Diamonds",
    "C": "Clubs",
}
_RANK_NAMES: dict[str, str] = {
    "J": "Jack",
    "Q": "Queen",
    "K": "King",
    "A": "Ace",
    "T": "Ten",
}


class LeducEnvException(RuntimeError):
    """Raised when a caller attempts an illegal Leduc Hold'em transition."""


def rank2int(rank: str) -> int | None:
    """Get the corresponding integer value of a card rank.

    Adapted directly from ``rlcard/utils/utils.py::rank2int``.
    """
    if rank == "":
        return -1
    if rank.isdigit():
        if 2 <= int(rank) <= 10:
            return int(rank)
        return None
    if rank == "A":
        return 14
    if rank == "T":
        return 10
    if rank == "J":
        return 11
    if rank == "Q":
        return 12
    if rank == "K":
        return 13
    return None


class Card:
    """Card storing suit and rank.

    Adapted directly from ``rlcard/games/base.py::Card``.
    """

    valid_suit = ("S", "H", "D", "C", "BJ", "RJ")
    valid_rank = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K")

    def __init__(self, suit: str, rank: str) -> None:
        if suit not in self.valid_suit:
            raise LeducEnvException(f"Invalid card suit {suit!r}")
        if rank not in self.valid_rank:
            raise LeducEnvException(f"Invalid card rank {rank!r}")
        self.suit = suit
        self.rank = rank

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Card):
            return self.rank == other.rank and self.suit == other.suit
        return NotImplemented

    def __hash__(self) -> int:
        suit_index = Card.valid_suit.index(self.suit)
        rank_index = Card.valid_rank.index(self.rank)
        return rank_index + 100 * suit_index

    def __str__(self) -> str:
        """String representation matching RLCard: rank + suit (e.g., ``'KS'``)."""
        return self.rank + self.suit

    def __repr__(self) -> str:
        return f"Card({self.suit!r}, {self.rank!r})"

    def get_index(self) -> str:
        """Index representation matching RLCard: suit + rank (e.g., ``'SK'``)."""
        return self.suit + self.rank

    def display_name(self) -> str:
        """Human-readable card name (e.g., ``'King of Spades'``)."""
        rank_name = _RANK_NAMES.get(self.rank, self.rank)
        suit_name = _SUIT_NAMES.get(self.suit, self.suit)
        return f"{rank_name} of {suit_name}"

    @classmethod
    def from_index(cls, code: str) -> Card:
        """Parses a suit+rank code such as ``'SK'`` (or reversed ``'KS'``)."""
        clean = str(code or "").strip().upper()
        if len(clean) != 2:
            raise LeducEnvException(f"Invalid Leduc card code {code!r}")
        if clean[0] in {"S", "H"} and clean[1] in {"J", "Q", "K"}:
            return cls(clean[0], clean[1])
        if clean[0] in {"J", "Q", "K"} and clean[1] in {"S", "H"}:
            return cls(clean[1], clean[0])
        raise LeducEnvException(
            f"Invalid Leduc card code {code!r}; expected one of {list(LEDUC_DECK_CODES)}"
        )


class LeducholdemDealer:
    """Leduc Hold'em dealer class.

    Adapted from ``rlcard/games/leducholdem/dealer.py`` and
    ``rlcard/games/limitholdem/dealer.py``.
    """

    def __init__(self, np_random: np.random.RandomState) -> None:
        self.np_random = np_random
        self.deck: list[Card] = [
            Card("S", "J"),
            Card("H", "J"),
            Card("S", "Q"),
            Card("H", "Q"),
            Card("S", "K"),
            Card("H", "K"),
        ]
        self.shuffle()
        self.pot: int = 0

    def shuffle(self) -> None:
        deck_view: Any = self.deck
        self.np_random.shuffle(deck_view)

    def deal_card(self) -> Card:
        if not self.deck:
            raise LeducEnvException("Cannot deal from an empty deck")
        return self.deck.pop()


class LeducholdemPlayer:
    """Leduc Hold'em player class.

    Adapted from ``rlcard/games/leducholdem/player.py``.
    """

    def __init__(self, player_id: int, np_random: np.random.RandomState) -> None:
        self.np_random = np_random
        self.player_id: int = int(player_id)
        self.status: str = "alive"
        self.hand: Card | None = None
        self.in_chips: int = 0

    def get_state(
        self,
        public_card: Card | None,
        all_chips: list[int],
        legal_actions: list[str],
    ) -> dict[str, Any]:
        return {
            "hand": self.hand.get_index() if self.hand is not None else None,
            "public_card": public_card.get_index() if public_card is not None else None,
            "all_chips": list(all_chips),
            "my_chips": self.in_chips,
            "legal_actions": list(legal_actions),
        }

    def get_player_id(self) -> int:
        return self.player_id


class LeducholdemJudger:
    """Judger class for Leduc Hold'em.

    Adapted from ``rlcard/games/leducholdem/judger.py``.
    """

    def __init__(self, np_random: np.random.RandomState) -> None:
        self.np_random = np_random

    @staticmethod
    def judge_game(
        players: Sequence[LeducholdemPlayer],
        public_card: Card | None,
    ) -> list[float]:
        """Judge the winners and compute chip payoffs.

        Rules (matching upstream RLCard):
        1. If every player folds except one, the sole alive player wins.
        2. Otherwise, if an alive player's hole card matches ``public_card``
           rank, that player wins (pair beats any high card).
        3. Otherwise, the alive player(s) with the highest card rank win
           (ties split the pot equally).
        """
        winners = [0] * len(players)
        fold_count = 0
        ranks: list[int] = []
        alive_idx = 0
        for idx, player in enumerate(players):
            if player.hand is None:
                raise LeducEnvException(f"Player {idx} has no hole card")
            rank_val = rank2int(player.hand.rank)
            ranks.append(-1 if rank_val is None else int(rank_val))
            if player.status == "folded":
                fold_count += 1
            elif player.status == "alive":
                alive_idx = idx
        if fold_count == (len(players) - 1):
            winners[alive_idx] = 1

        if sum(winners) < 1:
            if public_card is None:
                raise LeducEnvException("Cannot judge showdown without a public card")
            for idx, player in enumerate(players):
                if (
                    player.status == "alive"
                    and player.hand is not None
                    and player.hand.rank == public_card.rank
                ):
                    winners[idx] = 1
                    break

        if sum(winners) < 1:
            alive_ranks = [
                ranks[i] for i, player in enumerate(players) if player.status == "alive"
            ]
            max_rank = max(alive_ranks)
            for idx, player in enumerate(players):
                if player.status == "alive" and ranks[idx] == max_rank:
                    winners[idx] = 1

        total = sum(p.in_chips for p in players)
        each_win = float(total) / sum(winners)

        payoffs: list[float] = []
        for idx, player in enumerate(players):
            if winners[idx] == 1:
                payoffs.append(each_win - player.in_chips)
            else:
                payoffs.append(float(-player.in_chips))
        return payoffs


class LeducholdemRound:
    """Betting round state machine for Leduc Hold'em.

    Adapted from ``rlcard/games/leducholdem/round.py`` and
    ``rlcard/games/limitholdem/round.py``.
    """

    def __init__(
        self,
        raise_amount: int,
        allowed_raise_num: int,
        num_players: int,
        np_random: np.random.RandomState,
    ) -> None:
        self.np_random = np_random
        self.game_pointer: int | None = None
        self.raise_amount: int = int(raise_amount)
        self.allowed_raise_num: int = int(allowed_raise_num)
        self.num_players: int = int(num_players)
        self.have_raised: int = 0
        self.not_raise_num: int = 0
        self.raised: list[int] = [0 for _ in range(self.num_players)]
        self.player_folded: bool | None = None

    def start_new_round(
        self,
        game_pointer: int,
        raised: Sequence[int] | None = None,
    ) -> None:
        self.game_pointer = int(game_pointer)
        self.have_raised = 0
        self.not_raise_num = 0
        if raised is not None:
            self.raised = [int(value) for value in raised]
        else:
            self.raised = [0 for _ in range(self.num_players)]

    def proceed_round(
        self,
        players: Sequence[LeducholdemPlayer],
        action: str,
    ) -> int:
        if self.game_pointer is None:
            raise LeducEnvException("Round has not been started")
        legal = self.get_legal_actions()
        if action not in legal:
            raise LeducEnvException(
                f"{action!r} is not legal action. Legal actions: {legal}"
            )

        gp = self.game_pointer
        if action == "call":
            diff = max(self.raised) - self.raised[gp]
            self.raised[gp] = max(self.raised)
            players[gp].in_chips += diff
            self.not_raise_num += 1
        elif action == "raise":
            diff = max(self.raised) - self.raised[gp] + self.raise_amount
            self.raised[gp] = max(self.raised) + self.raise_amount
            players[gp].in_chips += diff
            self.have_raised += 1
            self.not_raise_num = 1
        elif action == "fold":
            players[gp].status = "folded"
            self.player_folded = True
        elif action == "check":
            self.not_raise_num += 1

        self.game_pointer = (gp + 1) % self.num_players
        while players[self.game_pointer].status == "folded":
            self.game_pointer = (self.game_pointer + 1) % self.num_players

        return self.game_pointer

    def get_legal_actions(self) -> list[str]:
        if self.game_pointer is None:
            raise LeducEnvException("Round has not been started")
        full_actions = list(ACTIONS)
        if self.have_raised >= self.allowed_raise_num:
            full_actions.remove("raise")
        if self.raised[self.game_pointer] < max(self.raised):
            full_actions.remove("check")
        if self.raised[self.game_pointer] == max(self.raised):
            full_actions.remove("call")
        return full_actions

    def is_over(self) -> bool:
        return self.not_raise_num >= self.num_players


class LeducConfig(BaseModel):
    """Declarative configuration for one Leduc Hold'em hand."""

    model_config = ConfigDict(extra="forbid", validate_assignment=False)

    num_players: int = 2
    small_blind: int = 1
    big_blind: int = 2
    raise_amount: int = 2
    allowed_raise_num: int = 2
    hands: list[str] | None = None
    public_card: str | None = None
    small_blind_player: int | None = None
    table_talk: bool = False
    seed: int = 0

    @field_validator("num_players")
    @classmethod
    def _validate_num_players(cls, value: int) -> int:
        n = int(value)
        if n < 2 or n > 5:
            raise ValueError(f"num_players must be in 2..5 for a 6-card deck, got {n}")
        return n

    @field_validator("hands", mode="before")
    @classmethod
    def _validate_hands(cls, value: Any) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
            raise ValueError("hands must be a sequence of Leduc card codes")
        codes = [Card.from_index(str(item)).get_index() for item in value]
        if len(set(codes)) != len(codes):
            raise ValueError("hands must contain distinct cards")
        return codes

    @field_validator("public_card", mode="before")
    @classmethod
    def _validate_public_card(cls, value: Any) -> str | None:
        if value is None:
            return None
        return Card.from_index(str(value)).get_index()

    @field_validator("small_blind_player")
    @classmethod
    def _validate_sb_player(cls, value: int | None) -> int | None:
        if value is None:
            return None
        idx = int(value)
        if idx < 0:
            raise ValueError(f"small_blind_player must be non-negative, got {idx}")
        return idx

    @classmethod
    def from_presets(cls, presets: Mapping[str, Any]) -> LeducConfig:
        small_blind = int(presets.get("small_blind", 1))
        big_blind = int(presets.get("big_blind", 2 * small_blind))
        raise_amount = int(presets.get("raise_amount", big_blind))
        raw_hands = presets.get("hands")
        raw_pub = presets.get("public_card")
        raw_sb = presets.get("small_blind_player")
        return cls(
            num_players=int(presets.get("num_players", 2)),
            small_blind=small_blind,
            big_blind=big_blind,
            raise_amount=raise_amount,
            allowed_raise_num=int(presets.get("allowed_raise_num", 2)),
            hands=None if raw_hands is None else list(raw_hands),
            public_card=None if raw_pub is None else str(raw_pub),
            small_blind_player=None if raw_sb is None else int(raw_sb),
            table_talk=bool(presets.get("table_talk", False)),
            seed=int(presets.get("seed", 0)),
        )


class LeducholdemGame:
    """Two-round Leduc Hold'em game engine adapted from ``datamllab/rlcard``.

    Preserves exact upstream methods and rules from
    ``rlcard/games/leducholdem/game.py`` and ``rlcard/games/limitholdem/game.py``:
    - ``init_game(...) -> (state, current_player)``
    - ``step(action) -> (state, current_player)``
    - ``step_back() -> bool``
    - ``get_state(player) -> dict``
    - ``get_legal_actions() -> list[str]``
    - ``is_over() -> bool``
    - ``get_payoffs() -> np.ndarray`` (normalized by ``big_blind``)
    """

    def __init__(
        self,
        allow_step_back: bool = False,
        num_players: int = 2,
        *,
        seed: int | None = None,
        small_blind: int = 1,
        big_blind: int | None = None,
        raise_amount: int | None = None,
        allowed_raise_num: int = 2,
    ) -> None:
        self.allow_step_back: bool = bool(allow_step_back)
        self.np_random: np.random.RandomState = np.random.RandomState(seed)

        self.small_blind: int = int(small_blind)
        self.big_blind: int = (
            2 * self.small_blind if big_blind is None else int(big_blind)
        )
        self.raise_amount: int = (
            self.big_blind if raise_amount is None else int(raise_amount)
        )
        self.allowed_raise_num: int = int(allowed_raise_num)
        self.num_players: int = int(num_players)

        self.dealer: LeducholdemDealer | None = None
        self.players: list[LeducholdemPlayer] = []
        self.judger: LeducholdemJudger | None = None
        self.public_card: Card | None = None
        self.game_pointer: int = 0
        self.small_blind_player: int = 0
        self.big_blind_player: int = 1
        self.round: LeducholdemRound | None = None
        self.round_counter: int = 0
        self.history: list[Any] = []
        self.action_history: list[dict[str, Any]] = []

    def configure(self, game_config: Mapping[str, Any]) -> None:
        """Specify game-specific parameters, matching RLCard's ``configure``."""
        if "game_num_players" in game_config:
            self.num_players = int(game_config["game_num_players"])
        if "small_blind" in game_config:
            self.small_blind = int(game_config["small_blind"])
        if "big_blind" in game_config:
            self.big_blind = int(game_config["big_blind"])
        if "raise_amount" in game_config:
            self.raise_amount = int(game_config["raise_amount"])
        if "allowed_raise_num" in game_config:
            self.allowed_raise_num = int(game_config["allowed_raise_num"])

    @classmethod
    def from_config(
        cls,
        config: LeducConfig,
        *,
        allow_step_back: bool = False,
        seed: int | None = None,
    ) -> LeducholdemGame:
        effective_seed = config.seed if seed is None else int(seed)
        game = cls(
            allow_step_back=allow_step_back,
            num_players=config.num_players,
            seed=effective_seed,
            small_blind=config.small_blind,
            big_blind=config.big_blind,
            raise_amount=config.raise_amount,
            allowed_raise_num=config.allowed_raise_num,
        )
        game.init_game(
            hands=config.hands,
            public_card=config.public_card,
            small_blind_player=config.small_blind_player,
        )
        return game

    @classmethod
    def from_presets(
        cls,
        presets: Mapping[str, Any],
        *,
        allow_step_back: bool = False,
        seed: int | None = None,
    ) -> LeducholdemGame:
        config = LeducConfig.from_presets(presets)
        return cls.from_config(config, allow_step_back=allow_step_back, seed=seed)

    def init_game(
        self,
        *,
        hands: Sequence[str] | None = None,
        public_card: str | None = None,
        small_blind_player: int | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Initialize a Leduc Hold'em hand.

        When ``hands``, ``public_card``, and ``small_blind_player`` are omitted,
        this matches ``rlcard/games/leducholdem/game.py::LeducholdemGame.init_game``
        step-for-step. Optional overrides support deterministic duplicate-deal
        evaluation without altering the betting or showdown state machine.
        """
        self.dealer = LeducholdemDealer(self.np_random)
        self.players = [
            LeducholdemPlayer(i, self.np_random) for i in range(self.num_players)
        ]
        self.judger = LeducholdemJudger(self.np_random)

        if hands is not None or public_card is not None:
            used_codes: set[str] = set()
            hand_cards: list[Card] = []
            if hands is not None:
                if len(hands) != self.num_players:
                    raise LeducEnvException(
                        f"Expected {self.num_players} hands, got {len(hands)}"
                    )
                for code in hands:
                    card = Card.from_index(code)
                    idx = card.get_index()
                    if idx in used_codes:
                        raise LeducEnvException(f"Duplicate card {idx!r} in preset deal")
                    used_codes.add(idx)
                    hand_cards.append(card)
            pub_obj: Card | None = None
            if public_card is not None:
                pub_obj = Card.from_index(public_card)
                pub_idx = pub_obj.get_index()
                if pub_idx in used_codes:
                    raise LeducEnvException(
                        f"Public card {pub_idx!r} duplicates a player hole card"
                    )
                used_codes.add(pub_idx)

            # Remove fixed cards from shuffled deck and place fixed public card
            # on top so dealer.deal_card() deals it cleanly at end of round 0.
            remaining = [
                c for c in self.dealer.deck if c.get_index() not in used_codes
            ]
            self.dealer.deck = remaining
            if hands is not None:
                for i, card in enumerate(hand_cards):
                    self.players[i].hand = card
            else:
                for i in range(self.num_players):
                    self.players[i].hand = self.dealer.deal_card()
            if pub_obj is not None:
                self.dealer.deck.append(pub_obj)
        else:
            for i in range(self.num_players):
                self.players[i].hand = self.dealer.deal_card()

        if small_blind_player is None:
            s = int(self.np_random.randint(0, self.num_players))
        else:
            s = int(small_blind_player)
            if not (0 <= s < self.num_players):
                raise LeducEnvException(
                    f"small_blind_player must be in 0..{self.num_players - 1}, got {s}"
                )
        b = (s + 1) % self.num_players
        self.small_blind_player = s
        self.big_blind_player = b
        self.players[b].in_chips = self.big_blind
        self.players[s].in_chips = self.small_blind
        self.public_card = None
        self.game_pointer = s

        self.round = LeducholdemRound(
            raise_amount=self.raise_amount,
            allowed_raise_num=self.allowed_raise_num,
            num_players=self.num_players,
            np_random=self.np_random,
        )
        self.round.start_new_round(
            game_pointer=self.game_pointer,
            raised=[p.in_chips for p in self.players],
        )

        self.round_counter = 0
        self.history = []
        self.action_history = []

        state = self.get_state(self.game_pointer)
        return state, self.game_pointer

    def step(self, action: str) -> tuple[dict[str, Any], int]:
        """Advance the game by one betting action."""
        if self.round is None or self.dealer is None:
            raise LeducEnvException("Game must be initialized with init_game() first")
        if self.is_over():
            raise LeducEnvException("Game is already over")

        if self.allow_step_back:
            r = copy(self.round)
            r_raised = copy(self.round.raised)
            gp = self.game_pointer
            r_c = self.round_counter
            d_deck = copy(self.dealer.deck)
            p = copy(self.public_card)
            ps = [copy(self.players[i]) for i in range(self.num_players)]
            ps_hand = [copy(self.players[i].hand) for i in range(self.num_players)]
            a_hist = copy(self.action_history)
            self.history.append((r, r_raised, gp, r_c, d_deck, p, ps, ps_hand, a_hist))

        actor_id = self.game_pointer
        round_before = self.round_counter
        chips_before = self.players[actor_id].in_chips
        self.game_pointer = self.round.proceed_round(self.players, action)
        chips_added = self.players[actor_id].in_chips - chips_before
        self.action_history.append(
            {
                "round": round_before,
                "player_id": actor_id,
                "action": action,
                "chips_added": chips_added,
                "pot": sum(pl.in_chips for pl in self.players),
            }
        )

        if self.round.is_over():
            if self.round_counter == 0:
                self.public_card = self.dealer.deal_card()
                self.round.raise_amount = 2 * self.raise_amount
            self.round_counter += 1
            self.round.start_new_round(self.game_pointer)

        state = self.get_state(self.game_pointer)
        return state, self.game_pointer

    def step_back(self) -> bool:
        """Restore the previous state snapshot when ``allow_step_back=True``."""
        if not self.history or self.dealer is None:
            return False
        (
            self.round,
            r_raised,
            self.game_pointer,
            self.round_counter,
            d_deck,
            self.public_card,
            self.players,
            ps_hand,
            a_hist,
        ) = self.history.pop()
        if self.round is not None:
            self.round.raised = r_raised
        self.dealer.deck = d_deck
        for i, hand in enumerate(ps_hand):
            self.players[i].hand = hand
        self.action_history = a_hist
        return True

    def get_num_players(self) -> int:
        return self.num_players

    @staticmethod
    def get_num_actions() -> int:
        return len(ACTIONS)

    def get_player_id(self) -> int:
        return self.game_pointer

    def get_legal_actions(self) -> list[str]:
        if self.round is None:
            raise LeducEnvException("Game must be initialized with init_game() first")
        return self.round.get_legal_actions()

    def get_state(self, player: int) -> dict[str, Any]:
        chips = [self.players[i].in_chips for i in range(self.num_players)]
        legal_actions = self.get_legal_actions()
        state = self.players[player].get_state(
            self.public_card, chips, legal_actions
        )
        state["current_player"] = self.game_pointer
        return state

    def is_over(self) -> bool:
        alive_players = [1 if p.status == "alive" else 0 for p in self.players]
        if sum(alive_players) == 1:
            return True
        return self.round_counter >= 2

    def get_chips_payoffs(self) -> list[float]:
        if self.judger is None:
            raise LeducEnvException("Game must be initialized with init_game() first")
        return self.judger.judge_game(self.players, self.public_card)

    def get_payoffs(self) -> np.ndarray:
        """Return payoffs normalized by ``big_blind``, matching RLCard."""
        chips_payoffs = self.get_chips_payoffs()
        result: np.ndarray = np.array(chips_payoffs, dtype=float) / float(self.big_blind)
        return result

    def get_perfect_information(self) -> dict[str, Any]:
        """Return full information dict matching ``rlcard/envs/leducholdem.py``."""
        return {
            "chips": [p.in_chips for p in self.players],
            "public_card": (
                self.public_card.get_index() if self.public_card is not None else None
            ),
            "hand_cards": [
                p.hand.get_index() if p.hand is not None else None for p in self.players
            ],
            "current_player": self.game_pointer,
            "current_round": self.round_counter,
            "legal_actions": self.get_legal_actions() if self.round is not None else [],
        }

    def encode_obs(self, player_id: int) -> np.ndarray:
        """36-dimensional RLCard observation vector from ``rlcard/envs/leducholdem.py``."""
        state = self.get_state(player_id)
        obs = np.zeros(36, dtype=float)
        hand = state["hand"]
        if hand is not None:
            obs[CARD2INDEX[hand]] = 1.0
        public_card = state["public_card"]
        if public_card is not None:
            obs[CARD2INDEX[public_card] + 3] = 1.0
        my_chips = int(state["my_chips"])
        opp_chips = int(sum(state["all_chips"]) - my_chips)
        obs[min(my_chips + 6, 20)] = 1.0
        obs[min(opp_chips + 21, 35)] = 1.0
        return obs


__all__ = [
    "ACTIONS",
    "CARD2INDEX",
    "LEDUC_DECK_CODES",
    "Card",
    "LeducConfig",
    "LeducEnvException",
    "LeducholdemDealer",
    "LeducholdemGame",
    "LeducholdemJudger",
    "LeducholdemPlayer",
    "LeducholdemRound",
    "rank2int",
]
