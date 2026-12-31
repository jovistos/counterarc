# Copyright 2023-2025 Avalon-LLM / Strategist Authors
# (Jonathan Light, Min Cai, Sheng Shen, Ziniu Hu, and collaborators)
# Modifications Copyright 2026 Jovan Drenovčanin
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Upstream Repository: https://github.com/jonathanmli/Avalon-LLM (Apache-2.0)

"""Vendored, instance-isolated Avalon rules state machine.

Adapted from the Avalon-LLM / AvalonBench environment implementation:
- Repository: https://github.com/jonathanmli/Avalon-LLM
- Original Authors: Jonathan Light, Min Cai, Sheng Shen, and Ziniu Hu
  (with Weiqin Chen, Guanzhi Wang, Xiusi Chen, Wei Cheng, and Yisong Yue on
  the Strategist follow-up).
- Papers:
  * Light, J., Cai, M., Shen, S., & Hu, Z. (2023). "AvalonBench: Evaluating
    LLMs Playing the Game of Avalon." arXiv:2310.05036.
  * Light, J., Cai, M., Chen, W., Wang, G., Chen, X., Cheng, W., Yue, Y., &
    Hu, Z. (2025). "Strategist: Self-improvement of LLM Decision Making via
    Bi-Level Tree Search." ICLR 2025, arXiv:2408.10635.

The rules match the upstream engine: quest sizes, fail requirements, phase
order, role visibility, and victory conditions are unchanged. Two upstream
problems are fixed at the vendoring boundary:

1. Game state is stored on each ``AvalonGameEnvironment`` instance rather than
   on the class, so matches can execute concurrently.
2. Randomness comes from a per-instance ``numpy.random.Generator``, so creating
   opponents or environments never mutates global RNG state.

Pydantic v1 ``.dict()`` calls and debug ``print`` statements are removed and
the missing ``quest_team_votes`` container is initialised.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator


class AvalonEnvException(RuntimeError):
    """Raised when a caller attempts an illegal rules transition."""


class AvalonBasicConfig(BaseModel):
    """Declarative rules configuration for one game variant."""

    model_config = ConfigDict(extra="forbid", validate_assignment=False)

    QUEST_PRESET: ClassVar[dict[int, list[list[Any]]]] = {
        5: [[3, 2], [2, 3, 2, 3, 3], [1, 1, 1, 1, 1]],
        6: [[4, 2], [2, 3, 4, 3, 4], [1, 1, 1, 1, 1]],
        7: [[4, 3], [2, 3, 3, 4, 4], [1, 1, 1, 2, 1]],
        8: [[5, 3], [3, 4, 4, 5, 5], [1, 1, 1, 2, 1]],
        9: [[6, 3], [3, 4, 4, 5, 5], [1, 1, 1, 2, 1]],
        10: [[6, 4], [3, 4, 4, 5, 5], [1, 1, 1, 2, 1]],
    }
    MAX_ROUNDS: ClassVar[int] = 5
    PHASES: ClassVar[dict[int, str]] = {
        0: "Team Selection",
        1: "Team Voting",
        2: "Quest Voting",
        3: "Assassination",
    }
    ROLES: ClassVar[dict[int, str]] = {
        0: "Merlin",
        1: "Percival",
        2: "Morgana",
        3: "Mordred",
        4: "Oberon",
        5: "Servant",
        6: "Minion",
        7: "Assassin",
    }
    ROLES_REVERSE: ClassVar[dict[str, int]] = {v: k for k, v in ROLES.items()}
    ROLES_TO_IS_GOOD: ClassVar[dict[int, bool]] = {
        0: True,
        1: True,
        2: False,
        3: False,
        4: False,
        5: True,
        6: False,
        7: False,
    }

    merlin: bool = True
    percival: bool = False
    morgana: bool = False
    mordred: bool = False
    oberon: bool = False

    num_players: int
    num_good: int
    num_evil: int
    num_players_for_quest: list[int]
    num_fails_for_quest: list[int]
    preset_flag: bool = False

    @field_validator("num_players_for_quest", "num_fails_for_quest", mode="before")
    @classmethod
    def _coerce_int_list(cls, value: Any) -> list[int]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
            raise ValueError("quest schedule must be an iterable of integers")
        return [int(item) for item in value]

    @classmethod
    def from_num_players(cls, num_players: int, **kwargs: Any) -> AvalonBasicConfig:
        players = int(num_players)
        if players not in cls.QUEST_PRESET:
            raise ValueError(f"Unsupported player count: {players}")
        side_counts, quest_sizes, fail_counts = cls.QUEST_PRESET[players]
        num_evil = int(side_counts[1])
        num_good = players - num_evil
        return cls(
            num_players=players,
            num_good=num_good,
            num_evil=num_evil,
            num_players_for_quest=list(quest_sizes),
            num_fails_for_quest=list(fail_counts),
            preset_flag=False,
            **kwargs,
        )

    @classmethod
    def from_presets(cls, presets: Mapping[str, Any]) -> AvalonBasicConfig:
        players = int(presets["num_players"])
        if players not in cls.QUEST_PRESET:
            raise ValueError(f"Unsupported player count: {players}")
        side_counts, quest_sizes, fail_counts = cls.QUEST_PRESET[players]
        num_evil = int(side_counts[1])
        num_good = players - num_evil
        role_names = list(presets.get("role_names", []))
        present = set(role_names)
        return cls(
            num_players=players,
            num_good=num_good,
            num_evil=num_evil,
            num_players_for_quest=list(quest_sizes),
            num_fails_for_quest=list(fail_counts),
            preset_flag=True,
            merlin="Merlin" in present,
            percival="Percival" in present,
            morgana="Morgana" in present,
            mordred="Mordred" in present,
            oberon="Oberon" in present,
        )


class AvalonGameEnvironment:
    """One isolated instance of the Avalon rules state machine."""

    # Re-declare class constants for convenient access via the environment.
    PHASES: ClassVar[dict[int, str]] = AvalonBasicConfig.PHASES
    ROLES: ClassVar[dict[int, str]] = AvalonBasicConfig.ROLES
    ROLES_REVERSE: ClassVar[dict[str, int]] = AvalonBasicConfig.ROLES_REVERSE
    MAX_ROUNDS: ClassVar[int] = AvalonBasicConfig.MAX_ROUNDS

    # Attributes copied from the declarative config by ``_configure``.
    merlin: bool
    percival: bool
    morgana: bool
    mordred: bool
    oberon: bool
    num_players: int
    num_good: int
    num_evil: int
    num_players_for_quest: list[int]
    num_fails_for_quest: list[int]
    preset_flag: bool
    config: AvalonBasicConfig
    roles: np.ndarray
    is_good: np.ndarray
    role_names: list[str]
    quest_leader: int
    quest_team_votes: list[int]
    round: int
    quest: int
    phase: int
    turn: int
    done: bool
    good_victory: bool
    quest_team: Any
    team_votes: list[int]
    quest_votes: list[int]
    quest_results: list[bool]
    _rng: np.random.Generator

    def __init__(self, config: AvalonBasicConfig, *, seed: int | None = None) -> None:
        self._configure(config, seed=seed)

    def _configure(self, config: AvalonBasicConfig, *, seed: int | None = None) -> None:
        for key, value in config.model_dump().items():
            setattr(self, key, value)
        self.config = config
        self._rng = np.random.default_rng(seed)
        self.role_names: list[str] = []
        self.quest_team_votes: list[int] = []
        self._initialize_trackers()
        if not self.preset_flag:
            self.reset()

    def _initialize_trackers(self) -> None:
        self.round = 0
        self.quest = 0
        self.phase = 0
        self.turn = 0
        self.done = False
        self.good_victory = False
        self.quest_leader = 0
        self.quest_team: list[int] | frozenset[int] = []
        self.team_votes: list[int] = []
        self.quest_votes: list[int] = []
        self.quest_results: list[bool] = []
        self.quest_team_votes = []
        self.roles = np.full(self.num_players, 5, dtype=int)
        self.is_good = np.full(self.num_players, True, dtype=bool)

    @classmethod
    def from_num_players(cls, num_players: int, *, seed: int | None = None) -> AvalonGameEnvironment:
        config = AvalonBasicConfig.from_num_players(num_players)
        return cls(config, seed=seed)

    @classmethod
    def from_presets(
        cls,
        presets: Mapping[str, Any],
        *,
        seed: int | None = None,
    ) -> AvalonGameEnvironment:
        config = AvalonBasicConfig.from_presets(presets)
        env = cls.__new__(cls)
        env._configure(config, seed=seed)
        env._load_preset(presets)
        return env

    def _load_preset(self, presets: Mapping[str, Any]) -> None:
        num_players = int(presets["num_players"])
        role_names = [str(role) for role in presets["role_names"]]
        if len(role_names) != num_players:
            raise AvalonEnvException("role_names length does not match num_players")
        unknown = [role for role in role_names if role not in self.ROLES_REVERSE]
        if unknown:
            raise AvalonEnvException(f"unknown role name(s): {unknown}")
        role_ids = [self.ROLES_REVERSE[role_name] for role_name in role_names]
        self.roles = np.asarray(role_ids, dtype=int)
        self.is_good = np.asarray(
            [bool(self.config.ROLES_TO_IS_GOOD[role_id]) for role_id in role_ids],
            dtype=bool,
        )
        self.role_names = role_names
        self.quest_leader = int(presets["quest_leader"]) % num_players
        self.round = 0
        self.quest = 0
        self.phase = 0
        self.turn = 0
        self.done = False
        self.good_victory = False
        self.quest_team = []
        self.team_votes = []
        self.quest_votes = []
        self.quest_results = []
        self.quest_team_votes = []

    def reset(self) -> list[str]:
        """Resets the match and reassigns roles using this instance's RNG."""
        self.round = 0
        self.quest = 0
        self.phase = 0
        self.turn = 0
        self.done = False
        self.good_victory = False
        self.quest_leader = int(self._rng.integers(0, self.num_players))
        self.quest_results = []
        self.quest_team = []
        self.team_votes = []
        self.quest_votes = []
        self.quest_team_votes = []
        return self.assign_roles()

    def assign_roles(self) -> list[str]:
        """Assigns sides and roles without touching global randomness."""
        self.is_good = np.full(self.num_players, True, dtype=bool)
        evil_players = np.asarray(
            self._rng.choice(self.num_players, self.num_evil, replace=False), dtype=int
        )
        self.is_good[evil_players] = False

        evil_roles = [7]
        if self.morgana:
            evil_roles.append(2)
        if self.mordred:
            evil_roles.append(3)
        if self.oberon:
            evil_roles.append(4)
        evil_roles += [6] * (self.num_evil - len(evil_roles))
        if len(evil_roles) != self.num_evil:
            raise AvalonEnvException(
                "role composition does not match num_evil for this variant"
            )
        evil_order = np.asarray(
            self._rng.permutation(len(evil_roles))[: self.num_evil], dtype=int
        )
        for player, role_index in zip(evil_players, evil_order, strict=True):
            self.roles[player] = evil_roles[int(role_index)]

        good_roles: list[int] = []
        if self.merlin:
            good_roles.append(0)
        if self.percival:
            good_roles.append(1)
        good_roles += [5] * (self.num_good - len(good_roles))
        if len(good_roles) != self.num_good:
            raise AvalonEnvException(
                "role composition does not match num_good for this variant"
            )
        good_players = np.asarray(np.where(self.is_good)[0], dtype=int)
        good_order = np.asarray(
            self._rng.permutation(len(good_roles))[: self.num_good], dtype=int
        )
        for player, role_index in zip(good_players, good_order, strict=True):
            self.roles[player] = good_roles[int(role_index)]

        self.role_names = [self.ROLES[int(role)] for role in self.roles]
        return list(self.role_names)

    def get_role(self, player: int) -> tuple[int, str, bool]:
        role_index = int(self.roles[player])
        return (role_index, self.ROLES[role_index], bool(self.is_good[player]))

    def get_roles(self) -> list[tuple[int, str, bool]]:
        return [
            (int(role), self.ROLES[int(role)], bool(self.is_good[player]))
            for player, role in enumerate(self.roles)
        ]

    def get_partial_sides(self, player: int) -> list[int]:
        """Returns deducible sides with ``-1`` for genuinely unknown players."""
        player = int(player)
        n = int(self.num_players)
        role_names = list(self.role_names)
        if not role_names:
            role_names = [self.config.ROLES[int(role)] for role in self.roles]
        own_role = role_names[player]
        present = set(role_names)
        sides = [-1] * n
        sides[player] = 1 if bool(self.is_good[player]) else 0
        if own_role == "Merlin":
            visible_evil = {"Assassin", "Morgana", "Minion", "Oberon"}
            has_hidden = "Mordred" in present
            for index in range(n):
                if index == player:
                    continue
                role = role_names[index]
                if role in visible_evil:
                    sides[index] = 0
                elif role == "Mordred":
                    sides[index] = -1
                elif not has_hidden:
                    sides[index] = 1
                else:
                    sides[index] = -1
        elif own_role in {"Assassin", "Morgana", "Mordred", "Minion"}:
            visible_evil = {"Assassin", "Morgana", "Mordred", "Minion"}
            has_hidden = "Oberon" in present
            for index in range(n):
                if index == player:
                    continue
                role = role_names[index]
                if role in visible_evil:
                    sides[index] = 0
                elif role == "Oberon":
                    sides[index] = -1
                elif not has_hidden:
                    sides[index] = 1
                else:
                    sides[index] = -1
        return sides

    def get_phase(self) -> tuple[int, str]:
        return (int(self.phase), self.config.PHASES[int(self.phase)])

    def get_quest_leader(self) -> int:
        return int(self.quest_leader)

    def get_team_size(self) -> int:
        index = int(self.turn)
        try:
            return int(self.num_players_for_quest[index])
        except IndexError:
            index = max(0, len(self.num_players_for_quest) - 1)
            self.turn = index
            return int(self.num_players_for_quest[index])

    def choose_quest_team(self, team: Iterable[int], leader: int) -> tuple[int, bool, int]:
        """Advances from team selection to voting after validating the proposal."""
        if self.done:
            raise AvalonEnvException("Game ended")
        if self.phase != 0:
            raise AvalonEnvException("Not in team selection phase")
        clean_team = list(dict.fromkeys(int(member) for member in team))
        if any(member < 0 or member >= self.num_players for member in clean_team):
            raise AvalonEnvException("team contains an invalid player")
        if len(clean_team) != int(self.num_players_for_quest[self.turn]):
            raise AvalonEnvException("Invalid team size")
        if int(leader) != int(self.quest_leader):
            raise AvalonEnvException("Not quest leader")
        self.quest_team = frozenset(clean_team)
        self.phase += 1
        self.quest_leader = (int(self.quest_leader) + 1) % int(self.num_players)
        return (int(self.phase), bool(self.done), int(self.quest_leader))

    def get_current_quest_team(self) -> Any:
        return self.quest_team

    def gather_team_votes(self, votes: Sequence[int]) -> tuple[int, bool, bool]:
        """Resolves simultaneous public ballots."""
        if self.done:
            raise AvalonEnvException("Game ended")
        if self.phase != 1:
            raise AvalonEnvException("Not in team voting phase")
        clean_votes = [int(vote) for vote in votes]
        if len(clean_votes) != int(self.num_players):
            raise AvalonEnvException("Invalid number of votes")
        self.team_votes = clean_votes
        self.quest_team_votes = list(clean_votes)
        if self.round == int(self.config.MAX_ROUNDS) - 1:
            self.phase += 1
            self.round = 0
            return (int(self.phase), bool(self.done), True)
        if sum(clean_votes) > self.num_players / 2:
            self.phase += 1
            self.round = 0
            return (int(self.phase), bool(self.done), True)
        self.phase = 0
        self.round += 1
        return (int(self.phase), bool(self.done), False)

    def get_quest_team_votes(self) -> list[int]:
        return list(self.quest_team_votes)

    def gather_quest_votes(self, votes: Sequence[int]) -> tuple[int, bool, bool, int]:
        """Resolves anonymous quest cards and advances the quest index."""
        if self.done:
            raise AvalonEnvException("Game ended")
        if self.phase != 2:
            raise AvalonEnvException("Not in quest voting phase")
        clean_votes = [int(vote) for vote in votes]
        if len(clean_votes) != int(self.num_players_for_quest[self.turn]):
            raise AvalonEnvException("Invalid number of votes")
        self.quest_votes = clean_votes
        num_fails = len(clean_votes) - sum(clean_votes)
        if num_fails >= int(self.num_fails_for_quest[self.turn]):
            self.quest_results.append(False)
            self.turn += 1
            if self.turn == 5:
                self.turn = 4
            if len(self.quest_results) - sum(self.quest_results) == 3:
                self.done = True
                self.good_victory = False
                return (int(self.phase), bool(self.done), False, int(num_fails))
            self.phase = 0
            return (int(self.phase), bool(self.done), False, int(num_fails))

        self.quest_results.append(True)
        self.turn += 1
        if self.turn == 5:
            self.turn = 4
        if sum(self.quest_results) == 3:
            self.phase += 1
        else:
            self.phase = 0
        return (int(self.phase), bool(self.done), True, int(num_fails))

    def get_assassin(self) -> int:
        matches = np.where(self.roles == 7)[0]
        if not len(matches):
            raise AvalonEnvException("No assassin role in this game")
        return int(matches[0])

    def choose_assassination_target(self, player: int, target: int) -> tuple[int, bool, bool]:
        """Resolves the terminal identification move."""
        if self.done:
            raise AvalonEnvException("Game ended")
        if self.phase != 3:
            raise AvalonEnvException("Not in assassination phase")
        if int(self.roles[int(player)]) != 7:
            raise AvalonEnvException("Not assassin")
        if bool(self.is_good[int(player)]):
            raise AvalonEnvException("Assassin cannot be good")
        if target < 0 or int(target) >= self.num_players:
            raise AvalonEnvException("Invalid assassination target")
        self.done = True
        if int(self.roles[int(target)]) == 0:
            self.good_victory = False
            return (int(self.phase), bool(self.done), False)
        if sum(self.quest_results) >= 3:
            self.good_victory = True
            return (int(self.phase), bool(self.done), True)
        self.good_victory = False
        return (int(self.phase), bool(self.done), False)


__all__ = ["AvalonBasicConfig", "AvalonEnvException", "AvalonGameEnvironment"]
