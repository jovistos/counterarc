# Copyright 2017 Aric Parkinson (taparkins/pydip, MIT License)
# Copyright 2021 DeepMind Technologies Limited & 2023 Welfare Diplomacy Authors
# (hannaherlebach/welfare_diplomacy_baselines, Apache-2.0 License)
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
# Original open-source implementations reused and adapted here:
#   1. DATC-Compliant Diplomacy Adjudicator & Standard Europe Map:
#      Repository: https://github.com/taparkins/pydip
#      Commit:     6144170e619af44d20f4eec69a2a5730553d56e3
#      License:    MIT (Copyright 2017 Aric Parkinson)
#      Algorithm:  Lucas Kruijswijk, "The Math of Adjudication" (DipMath Chp. 6,
#                  http://www.diplom.org/Zine/S2009M/Kruijswijk/DipMath_Chp6.htm)
#      Upstream files adapted:
#        - pydip/map/territory.py                  (Territory, CoastTerritory, LandTerritory, SeaTerritory)
#        - pydip/map/map.py                        (Map, SupplyCenterMap, OwnershipMap)
#        - pydip/map/predefined/vanilla_dip.py     (Standard Europe territory & adjacency graph)
#        - pydip/player/unit.py                    (UnitTypes, Unit)
#        - pydip/player/helpers.py                 (unit_can_enter, unit_can_support, convoy helpers)
#        - pydip/player/player.py                  (Player)
#        - pydip/player/command/command.py         (Command, MoveCommand, HoldCommand, SupportCommand,
#                                                   ConvoyMoveCommand, ConvoyTransportCommand)
#        - pydip/player/command/retreat_command.py (RetreatCommand, RetreatDisbandCommand, RetreatMoveCommand)
#        - pydip/player/command/adjustment_command.py (AdjustmentCommand, AdjustmentDisbandCommand,
#                                                      AdjustmentCreateCommand)
#        - pydip/turn/command_map.py               (CommandMap)
#        - pydip/turn/resolve.py                   (resolve_turn, compute_retreats)
#        - pydip/turn/retreat.py                   (resolve_retreats)
#        - pydip/turn/adjustment.py                (calculate_adjustments, resolve_adjustment)
#
#   2. Welfare Diplomacy Rules, Voluntary Disbanding, Welfare Points & Metrics:
#      Repositories:
#        - https://github.com/mukobi/welfare-diplomacy
#          Commit: 60520aaa4661e4c95abfd30ce6483990bb127567
#        - https://github.com/hannaherlebach/welfare_diplomacy_baselines
#          Commit: 6657a1ad485166dada1dba3cb09492869e69fb07 (Apache-2.0 License)
#      Papers:
#        - Mukobi, G., Erlebach, H., Lauffer, N., Hammond, L., Chan, A., & Clifton, J. (2023).
#          "Welfare Diplomacy: Benchmarking Language Model Cooperation."
#          NeurIPS 2023 Datasets and Benchmarks Track (arXiv:2310.08901).
#        - Anthony, T., Eccles, T., Tacchetti, A., Kramar, J., Gemp, I., Hudson, T. C.,
#          Porcel, N., Lanctot, M., Perolat, J., Everett, R., Werpachowski, R., Singh, S.,
#          Graepel, T., & Bachrach, Y. (2020).
#          "Learning to Play No-Press Diplomacy with Best Response Policy Iteration."
#          NeurIPS 2020 (arXiv:2006.04635).

"""Vendored, instance-isolated 3-4 Power (and 7-Power) Welfare Diplomacy engine.

Combines the MIT-licensed pure-Python DATC Diplomacy adjudicator from
``taparkins/pydip`` with the general-sum Welfare Diplomacy adjustment, voluntary
disarmament, Welfare Points (``WP += |centers| - |units|``), fixed-year horizon,
and Root Nash Social Welfare rules from ``mukobi/welfare-diplomacy`` and
``hannaherlebach/welfare_diplomacy_baselines``.

Two upstream ``pydip`` bugs are fixed at the vendoring boundary:
1. Module-global adjudication state (``resolution_map``, ``state_map``,
   ``dependency_list``) in ``pydip/turn/resolve.py`` is encapsulated in a
   per-call ``_AdjudicatorState`` so concurrent matches never collide.
2. The ``other.desination`` attribute typo in ``SupportCommand.__eq__`` and
   ``ConvoyTransportCommand.__eq__`` is corrected to ``other.destination``.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from functools import reduce
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator


class WelfareDiplomacyEnvException(RuntimeError):
    """Raised when an illegal Diplomacy or Welfare Diplomacy transition is attempted."""


# ============================================================================
# Part 1: Vendored taparkins/pydip Map, Territory, Unit, Command & Adjudicator
# ============================================================================


class Territory:
    """Base board territory adapted from ``pydip/map/territory.py``."""

    def __init__(self, name: str) -> None:
        self.name = str(name)

    def same_territory(self, other: Territory) -> bool:
        return self.name == other.name

    def __str__(self) -> str:
        return self.name


class CoastTerritory(Territory):
    """Coastal sub-territory of a LandTerritory (``pydip/map/territory.py``)."""

    def __init__(self, name: str, parent: LandTerritory) -> None:
        super().__init__(name)
        if not isinstance(parent, LandTerritory):
            raise WelfareDiplomacyEnvException("CoastTerritory parent must be LandTerritory")
        self.parent = parent

    def same_territory(self, other: Territory) -> bool:
        relevant = {self.parent.name} | {coast.name for coast in self.parent.coasts}
        return other.name in relevant

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CoastTerritory):
            return False
        if self.name != other.name or self.parent.name != other.parent.name:
            return False
        return {c.name for c in self.parent.coasts} == {c.name for c in other.parent.coasts}

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)


class LandTerritory(Territory):
    """Inland or coastal land province (``pydip/map/territory.py``)."""

    def __init__(self, name: str, coast_names: Sequence[str]) -> None:
        super().__init__(name)
        self.coasts: list[CoastTerritory] = [
            CoastTerritory(str(coast_name), self) for coast_name in coast_names
        ]

    def same_territory(self, other: Territory) -> bool:
        relevant = {self.name} | {coast.name for coast in self.coasts}
        return other.name in relevant

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LandTerritory):
            return False
        if self.name != other.name:
            return False
        return {c.name for c in self.coasts} == {c.name for c in other.coasts}

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)


class SeaTerritory(Territory):
    """Open water zone (``pydip/map/territory.py``)."""

    def __init__(self, name: str) -> None:
        super().__init__(name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SeaTerritory) and self.name == other.name

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)


class Map:
    """Diplomacy territory & adjacency graph adapted from ``pydip/map/map.py``."""

    def __init__(
        self,
        territory_descriptors: Sequence[Mapping[str, Any]],
        adjacencies: Sequence[tuple[str, str]],
    ) -> None:
        self.name_map: dict[str, Territory] = {}
        self.adjacency: dict[str, set[str]] = {}
        self._setup_name_map(territory_descriptors)
        self._setup_adjacencies(adjacencies)

    def __str__(self) -> str:
        return "\n".join(
            f"{territory}: {sorted(self.adjacency[name])}"
            for name, territory in self.name_map.items()
        )

    def relevant_name_for_territory(self, territory_name: str) -> str:
        territory = self.name_map[territory_name]
        if isinstance(territory, CoastTerritory):
            return territory.parent.name
        return territory_name

    def _setup_name_map(self, territory_descriptors: Sequence[Mapping[str, Any]]) -> None:
        for descriptor in territory_descriptors:
            name = str(descriptor["name"])
            if "coasts" in descriptor:
                land = LandTerritory(name, list(descriptor["coasts"]))
                self._add_territory(land)
                for coast in land.coasts:
                    self._add_territory(coast)
            else:
                self._add_territory(SeaTerritory(name))

    def _add_territory(self, territory: Territory) -> None:
        self.name_map[territory.name] = territory
        self.adjacency[territory.name] = set()

    def _setup_adjacencies(self, adjacencies: Sequence[tuple[str, str]]) -> None:
        for name_a, name_b in adjacencies:
            assert name_a in self.name_map, f"unknown territory {name_a!r}"
            assert name_b in self.name_map, f"unknown territory {name_b!r}"
            territory_a = self.name_map[name_a]
            territory_b = self.name_map[name_b]
            assert ~(
                isinstance(territory_a, LandTerritory) ^ isinstance(territory_b, LandTerritory)
            ), f"land/sea adjacency mismatch: {name_a!r} <-> {name_b!r}"
            assert name_b not in self.adjacency[name_a], f"duplicate edge {name_a!r}-{name_b!r}"
            self.adjacency[name_a].add(name_b)
            self.adjacency[name_b].add(name_a)


class SupplyCenterMap:
    """Supply-center overlay adapted from ``pydip/map/map.py``."""

    def __init__(self, game_map: Map, supply_centers: Iterable[str]) -> None:
        centers = {str(c) for c in supply_centers}
        assert centers <= set(game_map.name_map.keys())
        self.supply_centers: set[str] = centers
        self.game_map: Map = game_map


class OwnershipMap:
    """Owned and home supply-center state adapted from ``pydip/map/map.py``."""

    def __init__(
        self,
        supply_map: SupplyCenterMap,
        owned_territories: Mapping[str, Iterable[str]],
        home_territories: Mapping[str, Iterable[str]],
    ) -> None:
        self.owned_territories: dict[str, set[str]] = {
            str(p): {str(t) for t in terrs} for p, terrs in owned_territories.items()
        }
        self.home_territories: dict[str, set[str]] = {
            str(p): {str(t) for t in terrs} for p, terrs in home_territories.items()
        }
        for player in self.owned_territories:
            assert self.owned_territories[player] <= supply_map.supply_centers
            assert self.home_territories[player] <= supply_map.supply_centers
        self.supply_map = supply_map

    def territory_is_owned(self, player: str, territory_name: str) -> bool:
        relevant = self.supply_map.game_map.relevant_name_for_territory(territory_name)
        return relevant in self.owned_territories[player]

    def territory_is_home(self, player: str, territory_name: str) -> bool:
        relevant = self.supply_map.game_map.relevant_name_for_territory(territory_name)
        return relevant in self.home_territories[player]


class UnitTypes(Enum):
    """Army (``TROOP``) and Fleet (``FLEET``) unit types (``pydip/player/unit.py``)."""

    TROOP = 0
    FLEET = 1

    def __str__(self) -> str:
        return self.name


class Unit:
    """Board unit holding type and exact territory/coast name (``pydip/player/unit.py``)."""

    def __init__(self, unit_type: UnitTypes, position: str) -> None:
        self.unit_type = unit_type
        self.position = str(position)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Unit)
            and self.unit_type == other.unit_type
            and self.position == other.position
        )

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:
        return hash((self.unit_type, self.position))

    def __repr__(self) -> str:
        return f"[{self.unit_type} -- {self.position}]"


def unit_type_can_enter(unit_type: UnitTypes, territory: Territory) -> bool:
    if unit_type == UnitTypes.TROOP:
        return isinstance(territory, LandTerritory)
    if unit_type == UnitTypes.FLEET:
        return isinstance(territory, (SeaTerritory, CoastTerritory))
    raise ValueError(f"Invalid UnitType: {unit_type!r}")


def unit_can_enter(game_map: Map, unit: Unit, territory: Territory) -> bool:
    if territory.name not in game_map.adjacency[unit.position]:
        return False
    return unit_type_can_enter(unit.unit_type, territory)


def unit_can_support(game_map: Map, unit: Unit, territory: Territory) -> bool:
    territories_to_check: list[Territory] = [territory]
    if isinstance(territory, LandTerritory):
        territories_to_check.extend(territory.coasts)
    elif isinstance(territory, CoastTerritory):
        territories_to_check.append(territory.parent)
        territories_to_check.extend(territory.parent.coasts)
    return any(unit_can_enter(game_map, unit, candidate) for candidate in territories_to_check)


def territory_is_convoy_compatible(territory: Territory) -> bool:
    return isinstance(territory, LandTerritory) and len(territory.coasts) > 0


class Player:
    """Diplomacy power state adapted from ``pydip/player/player.py``."""

    def __init__(
        self,
        name: str,
        game_map: Map,
        starting_configuration: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self.name = str(name)
        self.game_map = game_map
        self.starting_territories: set[str] = set()
        self.units: list[Unit] = []
        for config in starting_configuration:
            terr_name = str(config["territory_name"])
            unit_type = config["unit_type"]
            assert terr_name in self.game_map.name_map
            territory = self.game_map.name_map[terr_name]
            parent = territory.parent if isinstance(territory, CoastTerritory) else territory
            assert parent.name not in self.starting_territories
            self.starting_territories.add(parent.name)
            if unit_type is None:
                continue
            assert unit_type_can_enter(unit_type, territory)
            self.units.append(Unit(unit_type, terr_name))

    def __repr__(self) -> str:
        return self.name

    def find_unit(self, territory: str) -> Unit:
        return next(unit for unit in self.units if unit.position == territory)


class Command:
    """Base movement-phase command (``pydip/player/command/command.py``)."""

    def __init__(self, player: Player, unit: Unit) -> None:
        assert unit in player.units, f"{unit} not in {player.name} units {player.units}"
        self.player = player
        self.unit = unit

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Command)
            and self.player.name == other.player.name
            and self.unit == other.unit
        )


class MoveCommand(Command):
    def __init__(self, player: Player, unit: Unit, destination: str) -> None:
        super().__init__(player, unit)
        game_map = self.player.game_map
        assert destination in game_map.name_map
        assert (
            unit_can_enter(game_map, unit, game_map.name_map[destination])
            or unit.position == destination
        )
        self.destination = str(destination)

    def __eq__(self, other: object) -> bool:
        return (
            super().__eq__(other)
            and isinstance(other, MoveCommand)
            and self.destination == other.destination
        )

    def __repr__(self) -> str:
        return f"{self.player.name}: {self.unit.unit_type} {self.unit.position} -> {self.destination}"


class HoldCommand(MoveCommand):
    def __init__(self, player: Player, unit: Unit) -> None:
        super().__init__(player, unit, unit.position)

    def __repr__(self) -> str:
        return f"{self.player.name}: {self.unit.unit_type} {self.unit.position} Hold"


class SupportCommand(Command):
    def __init__(
        self,
        player: Player,
        unit: Unit,
        supported_unit: Unit,
        destination: str,
    ) -> None:
        super().__init__(player, unit)
        self.supported_unit = supported_unit
        self.destination = str(destination)
        game_map = self.player.game_map
        assert self.destination in game_map.name_map
        destination_territory = game_map.name_map[self.destination]
        supported_territory = game_map.name_map[supported_unit.position]
        assert (
            self.destination == supported_unit.position
            or unit_can_enter(game_map, supported_unit, destination_territory)
            or (
                supported_unit.unit_type == UnitTypes.TROOP
                and territory_is_convoy_compatible(destination_territory)
                and territory_is_convoy_compatible(supported_territory)
            )
        )
        assert unit_can_support(game_map, unit, destination_territory)

    def __eq__(self, other: object) -> bool:
        return (
            super().__eq__(other)
            and isinstance(other, SupportCommand)
            and self.supported_unit == other.supported_unit
            and self.destination == other.destination
        )

    def __repr__(self) -> str:
        return (
            f"{self.player.name}: {self.unit.unit_type} {self.unit.position} "
            f"Supports {self.supported_unit.unit_type} {self.supported_unit.position} -> {self.destination}"
        )


class ConvoyMoveCommand(Command):
    def __init__(self, player: Player, unit: Unit, destination: str) -> None:
        super().__init__(player, unit)
        self.destination = str(destination)
        game_map = self.player.game_map
        current_territory = game_map.name_map[unit.position]
        destination_territory = game_map.name_map[self.destination]
        assert current_territory != destination_territory
        assert unit.unit_type == UnitTypes.TROOP
        assert territory_is_convoy_compatible(current_territory)
        assert territory_is_convoy_compatible(destination_territory)

    def __eq__(self, other: object) -> bool:
        return (
            super().__eq__(other)
            and isinstance(other, ConvoyMoveCommand)
            and self.destination == other.destination
        )


class ConvoyTransportCommand(Command):
    def __init__(
        self,
        player: Player,
        unit: Unit,
        transported_unit: Unit,
        destination: str,
    ) -> None:
        super().__init__(player, unit)
        self.transported_unit = transported_unit
        self.destination = str(destination)
        assert unit.unit_type == UnitTypes.FLEET
        game_map = self.player.game_map
        current_territory = game_map.name_map[unit.position]
        source_territory = game_map.name_map[transported_unit.position]
        destination_territory = game_map.name_map[self.destination]
        assert source_territory != destination_territory
        assert isinstance(current_territory, SeaTerritory)
        assert transported_unit.unit_type == UnitTypes.TROOP
        assert territory_is_convoy_compatible(source_territory)
        assert territory_is_convoy_compatible(destination_territory)

    def __eq__(self, other: object) -> bool:
        return (
            super().__eq__(other)
            and isinstance(other, ConvoyTransportCommand)
            and self.transported_unit == other.transported_unit
            and self.destination == other.destination
        )


class RetreatCommand(Command):
    def __init__(
        self,
        retreat_map: Mapping[str, Mapping[Unit, set[str] | None]],
        player: Player,
        unit: Unit,
    ) -> None:
        super().__init__(player, unit)
        assert unit in retreat_map[player.name]
        assert retreat_map[player.name][unit] is not None


class RetreatDisbandCommand(RetreatCommand):
    def __eq__(self, other: object) -> bool:
        return super().__eq__(other) and isinstance(other, RetreatDisbandCommand)


class RetreatMoveCommand(RetreatCommand):
    def __init__(
        self,
        retreat_map: Mapping[str, Mapping[Unit, set[str] | None]],
        player: Player,
        unit: Unit,
        destination: str,
    ) -> None:
        super().__init__(retreat_map, player, unit)
        assert destination in self.player.game_map.name_map
        allowed = retreat_map[player.name][unit]
        assert allowed is not None and destination in allowed
        self.destination = str(destination)

    def __eq__(self, other: object) -> bool:
        return (
            super().__eq__(other)
            and isinstance(other, RetreatMoveCommand)
            and self.destination == other.destination
        )


class AdjustmentCommand:
    def __init__(self, player: Player, unit: Unit) -> None:
        self.player = player
        self.unit = unit


class AdjustmentDisbandCommand(AdjustmentCommand):
    def __init__(self, player: Player, unit: Unit) -> None:
        super().__init__(player, unit)
        assert unit in player.units

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, AdjustmentDisbandCommand)
            and self.player.name == other.player.name
            and self.unit == other.unit
        )


class AdjustmentCreateCommand(AdjustmentCommand):
    def __init__(self, ownership_map: OwnershipMap, player: Player, unit: Unit) -> None:
        super().__init__(player, unit)
        unit_territory = ownership_map.supply_map.game_map.name_map[unit.position]
        assert ownership_map.territory_is_owned(player.name, unit.position)
        assert ownership_map.territory_is_home(player.name, unit.position)
        assert unit_type_can_enter(unit.unit_type, unit_territory)
        for existing_unit in player.units:
            existing_territory = ownership_map.supply_map.game_map.name_map[existing_unit.position]
            assert not unit_territory.same_territory(existing_territory)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, AdjustmentCreateCommand)
            and self.player.name == other.player.name
            and self.unit == other.unit
        )


class CommandMap:
    """Indexed lookup over one movement turn's commands (``pydip/turn/command_map.py``)."""

    def __init__(self, game_map: Map, commands: Sequence[Command]) -> None:
        self._game_map = game_map
        self._attacker_map: dict[str, list[MoveCommand]] = defaultdict(list)
        self._convoy_attacker_map: dict[str, list[ConvoyMoveCommand]] = defaultdict(list)
        self._transport_map: dict[tuple[str, str], list[ConvoyTransportCommand]] = defaultdict(list)
        self._support_map: dict[tuple[str, str], list[SupportCommand]] = defaultdict(list)
        self._home_map: dict[str, Command] = {}

        for cmd in commands:
            home_name = self._game_map.relevant_name_for_territory(cmd.unit.position)
            self._home_map[home_name] = cmd
            if isinstance(cmd, MoveCommand):
                dest_name = self._game_map.relevant_name_for_territory(cmd.destination)
                self._attacker_map[dest_name].append(cmd)
            elif isinstance(cmd, ConvoyMoveCommand):
                dest_name = self._game_map.relevant_name_for_territory(cmd.destination)
                self._convoy_attacker_map[dest_name].append(cmd)
            elif isinstance(cmd, ConvoyTransportCommand):
                src = self._game_map.relevant_name_for_territory(cmd.transported_unit.position)
                dst = self._game_map.relevant_name_for_territory(cmd.destination)
                self._transport_map[(src, dst)].append(cmd)
            elif isinstance(cmd, SupportCommand):
                src = self._game_map.relevant_name_for_territory(cmd.supported_unit.position)
                dst = self._game_map.relevant_name_for_territory(cmd.destination)
                self._support_map[(src, dst)].append(cmd)

    def get_attackers(self, territory_name: str) -> list[MoveCommand]:
        return self._attacker_map[self._game_map.relevant_name_for_territory(territory_name)]

    def get_convoy_attackers(self, territory_name: str) -> list[ConvoyMoveCommand]:
        return self._convoy_attacker_map[self._game_map.relevant_name_for_territory(territory_name)]

    def get_convoy_transports(self, source_name: str, destination_name: str) -> list[ConvoyTransportCommand]:
        src = self._game_map.relevant_name_for_territory(source_name)
        dst = self._game_map.relevant_name_for_territory(destination_name)
        return self._transport_map[(src, dst)]

    def get_supports(self, source_name: str, destination_name: str) -> list[SupportCommand]:
        src = self._game_map.relevant_name_for_territory(source_name)
        dst = self._game_map.relevant_name_for_territory(destination_name)
        return self._support_map[(src, dst)]

    def get_home_command(self, territory_name: str) -> Command | None:
        return self._home_map.get(self._game_map.relevant_name_for_territory(territory_name))


class ResolutionState(Enum):
    UNRESOLVED = 0
    GUESSING = 1
    RESOLVED = 2


class _AdjudicatorState:
    """Instance-isolated Lucas Kruijswijk DATC adjudicator (``pydip/turn/resolve.py``)."""

    def __init__(self, game_map: Map, command_map: CommandMap) -> None:
        self.game_map = game_map
        self.command_map = command_map
        self.resolution_map: dict[str, bool] = defaultdict(bool)
        self.state_map: dict[str, ResolutionState] = defaultdict(lambda: ResolutionState.UNRESOLVED)
        self.dependency_list: list[str] = []

    def resolve(self, cmd: Command) -> bool:
        territory = cmd.unit.position
        if self.state_map[territory] == ResolutionState.RESOLVED:
            return self.resolution_map[territory]
        if self.state_map[territory] == ResolutionState.GUESSING:
            if territory not in self.dependency_list:
                self.dependency_list.append(territory)
            return self.resolution_map[territory]

        old_len = len(self.dependency_list)
        self.resolution_map[territory] = False
        self.state_map[territory] = ResolutionState.GUESSING
        fail_guess = self._adjudicate(cmd)

        if old_len == len(self.dependency_list):
            if self.state_map[territory] != ResolutionState.RESOLVED:
                self.resolution_map[territory] = fail_guess
                self.state_map[territory] = ResolutionState.RESOLVED
            return fail_guess

        dep_subset = set(self.dependency_list[old_len:])
        if territory not in dep_subset:
            self.dependency_list.append(territory)
            self.resolution_map[territory] = fail_guess
            return fail_guess

        for dep_terr in dep_subset:
            self.state_map[dep_terr] = ResolutionState.UNRESOLVED
        self.dependency_list = self.dependency_list[:old_len]

        self.resolution_map[territory] = True
        self.state_map[territory] = ResolutionState.GUESSING
        success_guess = self._adjudicate(cmd)

        if fail_guess == success_guess:
            for dep_terr in dep_subset:
                self.state_map[dep_terr] = ResolutionState.UNRESOLVED
            self.dependency_list = self.dependency_list[:old_len]
            self.resolution_map[territory] = fail_guess
            self.state_map[territory] = ResolutionState.RESOLVED
            return fail_guess

        self._backup_rule(dep_subset)
        self.dependency_list = self.dependency_list[:old_len]
        return self.resolve(cmd)

    def _adjudicate(self, cmd: Command) -> bool:
        if isinstance(cmd, MoveCommand):
            return self._adjudicate_move(cmd)
        if isinstance(cmd, ConvoyMoveCommand):
            return self._adjudicate_convoy_move(cmd)
        if isinstance(cmd, ConvoyTransportCommand):
            return self._adjudicate_convoy_transport(cmd)
        if isinstance(cmd, SupportCommand):
            return self._adjudicate_support(cmd)
        raise ValueError(f"Unexpected command type {type(cmd).__name__}")

    def _backup_rule(self, dependency_set: set[str]) -> None:
        for dep_terr in dependency_set:
            dep = self.command_map.get_home_command(dep_terr)
            if isinstance(dep, MoveCommand):
                if isinstance(
                    self.command_map.get_home_command(dep.destination),
                    ConvoyTransportCommand,
                ):
                    self._apply_szykman(dependency_set)
                    return
        self._apply_circular_movement(dependency_set)

    def _apply_szykman(self, dependency_set: set[str]) -> None:
        for dep_terr in dependency_set:
            dep = self.command_map.get_home_command(dep_terr)
            if isinstance(dep, (ConvoyMoveCommand, ConvoyTransportCommand)):
                self.resolution_map[dep_terr] = False
                self.state_map[dep_terr] = ResolutionState.RESOLVED
            else:
                self.state_map[dep_terr] = ResolutionState.UNRESOLVED

    def _apply_circular_movement(self, dependency_set: set[str]) -> None:
        for dep_terr in dependency_set:
            dep = self.command_map.get_home_command(dep_terr)
            if isinstance(dep, (MoveCommand, ConvoyMoveCommand)):
                self.resolution_map[dep_terr] = True
                self.state_map[dep_terr] = ResolutionState.RESOLVED
            else:
                self.state_map[dep_terr] = ResolutionState.UNRESOLVED

    def _adjudicate_convoy_move(self, cmd: ConvoyMoveCommand) -> bool:
        if not self._has_path(cmd):
            return False
        return self._adjudicate_move(cmd)

    def _adjudicate_convoy_transport(self, cmd: ConvoyTransportCommand) -> bool:
        return not self._is_dislodged(cmd.unit)

    def _has_path(self, cmd: ConvoyMoveCommand) -> bool:
        visited: set[str] = set()
        source = cmd.unit.position
        destination = cmd.destination
        transports = self.command_map.get_convoy_transports(source, destination)
        transport_terrs = {t.unit.position for t in transports}

        starting = self.game_map.name_map[source]
        assert isinstance(starting, LandTerritory)
        if not starting.coasts:
            return False
        coastal_adj = reduce(
            set.__or__,
            [self.game_map.adjacency[coast.name] for coast in starting.coasts],
        )
        sea_adj = [
            t for t in coastal_adj if isinstance(self.game_map.name_map[t], SeaTerritory)
        ]
        to_visit = [t for t in transport_terrs if t in sea_adj]

        while to_visit:
            visiting = to_visit.pop()
            visited.add(visiting)
            home_cmd = self.command_map.get_home_command(visiting)
            if home_cmd is None or not self.resolve(home_cmd):
                continue
            adjacent = [self.game_map.name_map[adj] for adj in self.game_map.adjacency[visiting]]
            adjacent_land = {
                coast.parent.name for coast in adjacent if isinstance(coast, CoastTerritory)
            }
            if destination in adjacent_land:
                return True
            next_nodes = [
                terr.name
                for terr in adjacent
                if terr.name not in visited and terr.name in transport_terrs
            ]
            to_visit = next_nodes + to_visit
        return False

    def _adjudicate_move(self, cmd: MoveCommand | ConvoyMoveCommand) -> bool:
        attack = self._attack_strength(cmd)
        prevent_combatants = self._get_prevent_combatants(cmd)
        high_prevent = max(
            [self._prevent_strength(c) for c in prevent_combatants] + [0]
        )
        if attack <= high_prevent:
            return False
        h2h = self._get_head_to_head_combatant(cmd)
        if h2h is not None:
            return attack > self._defend_strength(h2h)
        return attack > self.hold_strength(cmd.destination)

    def _get_prevent_combatants(
        self, cmd: MoveCommand | ConvoyMoveCommand
    ) -> list[MoveCommand | ConvoyMoveCommand]:
        combatants: list[MoveCommand | ConvoyMoveCommand] = []
        combatants.extend(self.command_map.get_attackers(cmd.destination))
        combatants.extend(self.command_map.get_convoy_attackers(cmd.destination))
        return [c for c in combatants if c != cmd]

    def _get_head_to_head_combatant(
        self, cmd: MoveCommand | ConvoyMoveCommand
    ) -> MoveCommand | None:
        if isinstance(cmd, ConvoyMoveCommand):
            return None
        potential = self.command_map.get_home_command(cmd.destination)
        if isinstance(potential, MoveCommand):
            if _same_territory_by_name(self.game_map, cmd.unit.position, potential.destination):
                return potential
        return None

    def _attack_strength(self, cmd: MoveCommand | ConvoyMoveCommand) -> int:
        if isinstance(cmd, ConvoyMoveCommand) and not self._has_path(cmd):
            return 0
        attacked_cmd = self.command_map.get_home_command(cmd.destination)
        supporters = [
            c
            for c in self.command_map.get_supports(cmd.unit.position, cmd.destination)
            if self.resolve(c)
        ]
        if attacked_cmd is None:
            return 1 + len(supporters)
        if self._get_head_to_head_combatant(cmd) is None and isinstance(
            attacked_cmd, (MoveCommand, ConvoyMoveCommand)
        ):
            if self.resolve(attacked_cmd):
                return 1 + len(supporters)
        if attacked_cmd.player.name == cmd.player.name:
            return 0
        valid_supporters = [
            c for c in supporters if c.player.name != attacked_cmd.player.name
        ]
        return 1 + len(valid_supporters)

    def prevent_strength(self, cmd: MoveCommand | ConvoyMoveCommand) -> int:
        return self._prevent_strength(cmd)

    def _prevent_strength(self, cmd: MoveCommand | ConvoyMoveCommand) -> int:
        if isinstance(cmd, ConvoyMoveCommand) and not self._has_path(cmd):
            return 0
        h2h = self._get_head_to_head_combatant(cmd)
        if h2h is not None and self.resolve(h2h):
            return 0
        supporters = [
            c
            for c in self.command_map.get_supports(cmd.unit.position, cmd.destination)
            if self.resolve(c)
        ]
        return 1 + len(supporters)

    def _defend_strength(self, cmd: MoveCommand | ConvoyMoveCommand) -> int:
        supporters = [
            c
            for c in self.command_map.get_supports(cmd.unit.position, cmd.destination)
            if self.resolve(c)
        ]
        return 1 + len(supporters)

    def hold_strength(self, territory: str) -> int:
        home_cmd = self.command_map.get_home_command(territory)
        if home_cmd is None:
            return 0
        if isinstance(home_cmd, (MoveCommand, ConvoyMoveCommand)):
            return 0 if self.resolve(home_cmd) else 1
        supporters = [
            c for c in self.command_map.get_supports(territory, territory) if self.resolve(c)
        ]
        return 1 + len(supporters)

    def _adjudicate_support(self, cmd: SupportCommand) -> bool:
        if self._invalid_support(cmd):
            return False
        if self._indirect_non_convoy_attackers(cmd):
            return False
        for convoy_attacker in self._indirect_convoy_attackers(cmd):
            if self._has_path(convoy_attacker):
                return False
        return not self._is_dislodged(cmd.unit)

    def _invalid_support(self, cmd: SupportCommand) -> bool:
        supported_cmd = self.command_map.get_home_command(cmd.supported_unit.position)
        if isinstance(supported_cmd, (MoveCommand, ConvoyMoveCommand)):
            return not _same_territory_by_name(
                self.game_map, supported_cmd.destination, cmd.destination
            )
        return not _same_territory_by_name(
            self.game_map, cmd.destination, cmd.supported_unit.position
        )

    def _indirect_non_convoy_attackers(self, cmd: SupportCommand) -> list[MoveCommand]:
        return [
            c
            for c in self.command_map.get_attackers(cmd.unit.position)
            if not _same_territory_by_name(self.game_map, c.unit.position, cmd.destination)
            and c.player.name != cmd.player.name
        ]

    def _indirect_convoy_attackers(self, cmd: SupportCommand) -> list[ConvoyMoveCommand]:
        return [
            c
            for c in self.command_map.get_convoy_attackers(cmd.unit.position)
            if not _same_territory_by_name(self.game_map, c.unit.position, cmd.destination)
            and c.player.name != cmd.player.name
        ]

    def _is_dislodged(self, unit: Unit) -> bool:
        return any(self.resolve(attack) for attack in self._attackers(unit))

    def _attackers(self, unit: Unit) -> list[MoveCommand | ConvoyMoveCommand]:
        attackers: list[MoveCommand | ConvoyMoveCommand] = []
        attackers.extend(self.command_map.get_attackers(unit.position))
        attackers.extend(self.command_map.get_convoy_attackers(unit.position))
        return [
            c
            for c in attackers
            if _same_territory_by_name(self.game_map, c.destination, unit.position)
        ]


def _same_territory_by_name(game_map: Map, name_1: str, name_2: str) -> bool:
    return game_map.name_map[name_1].same_territory(game_map.name_map[name_2])


def _applicable_territories(game_map: Map, territory_name: str) -> set[str]:
    territory = game_map.name_map[territory_name]
    applicable = {territory_name}
    if isinstance(territory, LandTerritory):
        applicable |= {coast.name for coast in territory.coasts}
    elif isinstance(territory, CoastTerritory):
        applicable.add(territory.parent.name)
        applicable |= {coast.name for coast in territory.parent.coasts}
    return applicable


def _get_occupations(
    game_map: Map,
    commands: Sequence[Command],
    resolutions: Mapping[str, bool],
) -> set[str]:
    occupations: set[str] = set()
    for cmd in commands:
        if isinstance(cmd, (MoveCommand, ConvoyMoveCommand)) and resolutions[cmd.unit.position]:
            occupations |= _applicable_territories(game_map, cmd.destination)
        else:
            occupations |= _applicable_territories(game_map, cmd.unit.position)
    return occupations


def resolve_turn_with_details(
    game_map: Map,
    commands: Sequence[Command],
) -> tuple[dict[str, dict[Unit, set[str] | None]], dict[str, bool]]:
    """Resolves a movement phase and returns ``(retreat_map, command_succeeded_by_pos)``."""
    command_map = CommandMap(game_map, commands)
    adj = _AdjudicatorState(game_map, command_map)
    resolutions = {cmd.unit.position: adj.resolve(cmd) for cmd in commands}
    player_results: dict[str, dict[Unit, set[str] | None]] = defaultdict(dict)
    occupied = _get_occupations(game_map, commands, resolutions)

    for cmd in commands:
        pos = cmd.unit.position
        if resolutions[pos]:
            if isinstance(cmd, (MoveCommand, ConvoyMoveCommand)):
                moved = Unit(cmd.unit.unit_type, cmd.destination)
                player_results[cmd.player.name][moved] = None
            else:
                player_results[cmd.player.name][cmd.unit] = None
        else:
            direct_attackers = [
                c for c in command_map.get_attackers(pos) if resolutions[c.unit.position]
            ]
            convoy_attackers = [
                c for c in command_map.get_convoy_attackers(pos) if resolutions[c.unit.position]
            ]
            if not direct_attackers and not convoy_attackers:
                player_results[cmd.player.name][cmd.unit] = None
            else:
                options = [
                    t
                    for t in game_map.adjacency[pos]
                    if t not in occupied
                    and all(
                        t not in _applicable_territories(game_map, att.unit.position)
                        for att in direct_attackers
                    )
                    and adj.hold_strength(t) == 0
                    and all(
                        adj.prevent_strength(att) == 0
                        for att in command_map.get_attackers(t)
                    )
                ]
                player_results[cmd.player.name][cmd.unit] = set(options)

    return dict(player_results), resolutions


def resolve_turn(
    game_map: Map,
    commands: Sequence[Command],
) -> dict[str, dict[Unit, set[str] | None]]:
    """Exact ``pydip.turn.resolve.resolve_turn`` signature."""
    retreats, _ = resolve_turn_with_details(game_map, commands)
    return retreats


def resolve_retreats(
    retreat_map: Mapping[str, Mapping[Unit, set[str] | None]],
    commands: Sequence[RetreatCommand],
) -> dict[str, set[Unit]]:
    """Exact ``pydip.turn.retreat.resolve_retreats`` implementation."""
    assert all(isinstance(cmd, RetreatCommand) for cmd in commands)
    retreaters = {(cmd.player.name, cmd.unit) for cmd in commands}
    valid_retreaters: set[tuple[str, Unit]] = set()
    for player, units in retreat_map.items():
        valid_retreaters |= {(player, unit) for unit, opts in units.items() if opts is not None}
    assert retreaters == valid_retreaters

    result_map: dict[str, set[Unit]] = {player: set() for player in retreat_map}
    for player, units in retreat_map.items():
        for unit, opts in units.items():
            if opts is None:
                result_map[player].add(unit)

    move_cmds = [cmd for cmd in commands if isinstance(cmd, RetreatMoveCommand)]
    for cmd in move_cmds:
        others = [o for o in move_cmds if o != cmd]
        if all(
            not _same_territory_by_name(cmd.player.game_map, cmd.destination, o.destination)
            for o in others
        ):
            result_map[cmd.player.name].add(Unit(cmd.unit.unit_type, cmd.destination))
    return result_map


def calculate_adjustments(
    ownership_map: OwnershipMap,
    player_units: Mapping[str, Iterable[Unit]],
) -> tuple[OwnershipMap, dict[str, int]]:
    """Exact ``pydip.turn.adjustment.calculate_adjustments`` implementation."""
    all_players = list(ownership_map.owned_territories.keys())
    unit_sets = {p: set(player_units.get(p, ())) for p in all_players}
    new_owned: dict[str, set[str]] = {p: set() for p in all_players}
    game_map = ownership_map.supply_map.game_map

    for player in all_players:
        other_positions: set[str] = set()
        for other in all_players:
            if other != player:
                other_positions |= {
                    game_map.relevant_name_for_territory(u.position) for u in unit_sets[other]
                }
        for terr in ownership_map.owned_territories[player]:
            if terr not in other_positions and terr in ownership_map.supply_map.supply_centers:
                new_owned[player].add(terr)
        for unit in unit_sets[player]:
            rel = game_map.relevant_name_for_territory(unit.position)
            if rel in ownership_map.supply_map.supply_centers:
                new_owned[player].add(rel)

    new_ownership = OwnershipMap(
        ownership_map.supply_map,
        new_owned,
        ownership_map.home_territories,
    )
    adjustment_counts = {
        p: len(new_ownership.owned_territories[p]) - len(unit_sets[p]) for p in all_players
    }
    return new_ownership, adjustment_counts


def resolve_adjustment(
    ownership_map: OwnershipMap,
    adjustment_counts: Mapping[str, int],
    player_units: Mapping[str, set[Unit]],
    commands: Sequence[AdjustmentCommand],
    *,
    welfare: bool = False,
) -> dict[str, set[Unit]]:
    """Resolves Winter adjustments supporting both Standard and Welfare Diplomacy.

    When ``welfare=False``, matches ``pydip.turn.adjustment.resolve_adjustment``
    exactly.  When ``welfare=True``, implements ``mukobi/welfare-diplomacy``
    ``WELFARE`` rule (``diplomacy/engine/game.py`` lines 4954-5192):
    - A power may EITHER build up to ``max(0, |centers| - |units|)`` units on
      unoccupied owned home supply centers OR voluntarily disband any number of
      its existing units (never both building and disbanding in the same phase).
    - If ``|units| > |centers|``, civil-disorder fallback disbands down to
      ``|centers|`` alphabetically by territory name.
    """
    new_units: dict[str, set[Unit]] = {p: set(units) for p, units in player_units.items()}
    game_map = ownership_map.supply_map.game_map

    for player, count in adjustment_counts.items():
        p_cmds = [c for c in commands if c.player.name == player]
        if not welfare:
            if count < 0:
                disbands = _find_standard_disbands(player, -count, new_units[player], p_cmds)
                new_units[player] -= disbands
            elif count > 0:
                creates = _find_creates(game_map, count, p_cmds)
                new_units[player] |= creates
            continue

        # Welfare Diplomacy adjustment rules (mukobi/welfare-diplomacy)
        if count < 0:
            required = -count
            disband_cmds = [
                c.unit
                for c in p_cmds
                if isinstance(c, AdjustmentDisbandCommand) and c.unit in new_units[player]
            ]
            chosen: set[Unit] = set(disband_cmds)
            while len(chosen) < required and len(chosen) < len(new_units[player]):
                remaining = sorted(
                    new_units[player] - chosen,
                    key=lambda u: u.position.lower(),
                )
                chosen.add(remaining[0])
            new_units[player] -= chosen
        else:
            # Power has |centers| >= |units|: may EITHER build (if count > 0) OR disband, not both.
            if not p_cmds:
                continue
            first_cmd = p_cmds[0]
            if isinstance(first_cmd, AdjustmentCreateCommand) and count > 0:
                creates = _find_creates(game_map, count, p_cmds)
                new_units[player] |= creates
            elif isinstance(first_cmd, AdjustmentDisbandCommand):
                disbands = {
                    c.unit
                    for c in p_cmds
                    if isinstance(c, AdjustmentDisbandCommand) and c.unit in new_units[player]
                }
                new_units[player] -= disbands

    return new_units


def _find_standard_disbands(
    player: str,
    expected_disband_count: int,
    units: set[Unit],
    commands: Sequence[AdjustmentCommand],
) -> set[Unit]:
    _ = player
    filtered = [
        c.unit for c in commands if isinstance(c, AdjustmentDisbandCommand) and c.unit in units
    ]
    disbands = set(filtered[:expected_disband_count])
    while len(disbands) < expected_disband_count and len(disbands) < len(units):
        remaining = sorted(units - disbands, key=lambda u: u.position.lower())
        disbands.add(remaining[0])
    return disbands


def _find_creates(
    game_map: Map,
    permitted_create_count: int,
    commands: Sequence[AdjustmentCommand],
) -> set[Unit]:
    filtered = [c for c in commands if isinstance(c, AdjustmentCreateCommand)]
    seen_terrs: set[str] = set()
    preserved: list[AdjustmentCreateCommand] = []
    for cmd in filtered:
        rel = game_map.relevant_name_for_territory(cmd.unit.position)
        if rel in seen_terrs:
            continue
        seen_terrs.add(rel)
        preserved.append(cmd)
    return {cmd.unit for cmd in preserved[:permitted_create_count]}


# ============================================================================
# Part 2: Standard Europe Graph (vanilla_dip.py) & 3-4 Power Induced Subgraphs
# ============================================================================

_VANILLA_TERRITORY_DESCRIPTORS: tuple[dict[str, Any], ...] = (
    # Sea Territories
    {"name": "Adriatic Sea"},
    {"name": "Aegean Sea"},
    {"name": "Baltic Sea"},
    {"name": "Barents Sea"},
    {"name": "Black Sea"},
    {"name": "Eastern Mediterranean Sea"},
    {"name": "English Channel"},
    {"name": "Gulf of Bothnia"},
    {"name": "Gulf of Lyon"},
    {"name": "Helgoland Bight"},
    {"name": "Ionian Sea"},
    {"name": "Irish Sea"},
    {"name": "Mid-Atlantic Ocean"},
    {"name": "North Atlantic Ocean"},
    {"name": "North Sea"},
    {"name": "Norwegian Sea"},
    {"name": "Skagerrak"},
    {"name": "Tyrrhenian Sea"},
    {"name": "Western Mediterranean Sea"},
    # Land Territories
    {"name": "Albania", "coasts": ["Albania Coast"]},
    {"name": "Apulia", "coasts": ["Apulia Coast"]},
    {"name": "Ankara", "coasts": ["Ankara Coast"]},
    {"name": "Armenia", "coasts": ["Armenia Coast"]},
    {"name": "Belgium", "coasts": ["Belgium Coast"]},
    {"name": "Berlin", "coasts": ["Berlin Coast"]},
    {"name": "Bohemia", "coasts": []},
    {"name": "Brest", "coasts": ["Brest Coast"]},
    {"name": "Budapest", "coasts": []},
    {"name": "Bulgaria", "coasts": ["Bulgaria North Coast", "Bulgaria South Coast"]},
    {"name": "Burgundy", "coasts": []},
    {"name": "Clyde", "coasts": ["Clyde Coast"]},
    {"name": "Constantinople", "coasts": ["Constantinople Coast"]},
    {"name": "Denmark", "coasts": ["Denmark Coast"]},
    {"name": "Edinburgh", "coasts": ["Edinburgh Coast"]},
    {"name": "Finland", "coasts": ["Finland Coast"]},
    {"name": "Gascony", "coasts": ["Gascony Coast"]},
    {"name": "Galicia", "coasts": []},
    {"name": "Greece", "coasts": ["Greece Coast"]},
    {"name": "Holland", "coasts": ["Holland Coast"]},
    {"name": "Kiel", "coasts": ["Kiel Coast"]},
    {"name": "London", "coasts": ["London Coast"]},
    {"name": "Liverpool", "coasts": ["Liverpool Coast"]},
    {"name": "Livonia", "coasts": ["Livonia Coast"]},
    {"name": "Marseilles", "coasts": ["Marseilles Coast"]},
    {"name": "Moscow", "coasts": []},
    {"name": "Munich", "coasts": []},
    {"name": "Naples", "coasts": ["Naples Coast"]},
    {"name": "Norway", "coasts": ["Norway Coast"]},
    {"name": "Paris", "coasts": []},
    {"name": "Picardy", "coasts": ["Picardy Coast"]},
    {"name": "Piedmont", "coasts": ["Piedmont Coast"]},
    {"name": "Portugal", "coasts": ["Portugal Coast"]},
    {"name": "Prussia", "coasts": ["Prussia Coast"]},
    {"name": "Rome", "coasts": ["Rome Coast"]},
    {"name": "Ruhr", "coasts": []},
    {"name": "North Africa", "coasts": ["North Africa Coast"]},
    {"name": "Rumania", "coasts": ["Rumania Coast"]},
    {"name": "Serbia", "coasts": []},
    {"name": "Silesia", "coasts": []},
    {"name": "Sevastopol", "coasts": ["Sevastopol Coast"]},
    {"name": "Smyrna", "coasts": ["Smyrna Coast"]},
    {"name": "Spain", "coasts": ["Spain North Coast", "Spain South Coast"]},
    {"name": "St. Petersburg", "coasts": ["St. Petersburg North Coast", "St. Petersburg South Coast"]},
    {"name": "Sweden", "coasts": ["Sweden Coast"]},
    {"name": "Syria", "coasts": ["Syria Coast"]},
    {"name": "Trieste", "coasts": ["Trieste Coast"]},
    {"name": "Tunis", "coasts": ["Tunis Coast"]},
    {"name": "Tuscany", "coasts": ["Tuscany Coast"]},
    {"name": "Tyrolia", "coasts": []},
    {"name": "Ukraine", "coasts": []},
    {"name": "Venice", "coasts": ["Venice Coast"]},
    {"name": "Vienna", "coasts": []},
    {"name": "Warsaw", "coasts": []},
    {"name": "Wales", "coasts": ["Wales Coast"]},
    {"name": "Yorkshire", "coasts": ["Yorkshire Coast"]},
)

_VANILLA_ADJACENCIES: tuple[tuple[str, str], ...] = (
    # Sea Adjacencies
    ("North Atlantic Ocean", "Norwegian Sea"),
    ("North Atlantic Ocean", "Mid-Atlantic Ocean"),
    ("North Atlantic Ocean", "Irish Sea"),
    ("North Atlantic Ocean", "Clyde Coast"),
    ("North Atlantic Ocean", "Liverpool Coast"),
    ("Norwegian Sea", "North Sea"),
    ("Norwegian Sea", "Barents Sea"),
    ("Norwegian Sea", "Clyde Coast"),
    ("Norwegian Sea", "Edinburgh Coast"),
    ("Norwegian Sea", "Norway Coast"),
    ("Barents Sea", "Norway Coast"),
    ("Barents Sea", "St. Petersburg North Coast"),
    ("Mid-Atlantic Ocean", "Irish Sea"),
    ("Mid-Atlantic Ocean", "English Channel"),
    ("Mid-Atlantic Ocean", "Western Mediterranean Sea"),
    ("Mid-Atlantic Ocean", "North Africa Coast"),
    ("Mid-Atlantic Ocean", "Spain North Coast"),
    ("Mid-Atlantic Ocean", "Spain South Coast"),
    ("Mid-Atlantic Ocean", "Portugal Coast"),
    ("Mid-Atlantic Ocean", "Gascony Coast"),
    ("Mid-Atlantic Ocean", "Brest Coast"),
    ("Irish Sea", "English Channel"),
    ("Irish Sea", "Liverpool Coast"),
    ("Irish Sea", "Wales Coast"),
    ("English Channel", "Wales Coast"),
    ("English Channel", "London Coast"),
    ("English Channel", "North Sea"),
    ("English Channel", "Belgium Coast"),
    ("English Channel", "Picardy Coast"),
    ("English Channel", "Brest Coast"),
    ("North Sea", "Skagerrak"),
    ("North Sea", "Helgoland Bight"),
    ("North Sea", "Norway Coast"),
    ("North Sea", "Holland Coast"),
    ("North Sea", "Belgium Coast"),
    ("North Sea", "London Coast"),
    ("North Sea", "Yorkshire Coast"),
    ("North Sea", "Edinburgh Coast"),
    ("North Sea", "Denmark Coast"),
    ("Skagerrak", "Norway Coast"),
    ("Skagerrak", "Sweden Coast"),
    ("Skagerrak", "Denmark Coast"),
    ("Helgoland Bight", "Denmark Coast"),
    ("Helgoland Bight", "Kiel Coast"),
    ("Helgoland Bight", "Holland Coast"),
    ("Baltic Sea", "Sweden Coast"),
    ("Baltic Sea", "Gulf of Bothnia"),
    ("Baltic Sea", "Livonia Coast"),
    ("Baltic Sea", "Prussia Coast"),
    ("Baltic Sea", "Berlin Coast"),
    ("Baltic Sea", "Kiel Coast"),
    ("Baltic Sea", "Denmark Coast"),
    ("Gulf of Bothnia", "Finland Coast"),
    ("Gulf of Bothnia", "St. Petersburg South Coast"),
    ("Gulf of Bothnia", "Livonia Coast"),
    ("Gulf of Bothnia", "Sweden Coast"),
    ("Western Mediterranean Sea", "Spain South Coast"),
    ("Western Mediterranean Sea", "Gulf of Lyon"),
    ("Western Mediterranean Sea", "Tyrrhenian Sea"),
    ("Western Mediterranean Sea", "Tunis Coast"),
    ("Western Mediterranean Sea", "North Africa Coast"),
    ("Gulf of Lyon", "Marseilles Coast"),
    ("Gulf of Lyon", "Spain South Coast"),
    ("Gulf of Lyon", "Piedmont Coast"),
    ("Gulf of Lyon", "Tuscany Coast"),
    ("Gulf of Lyon", "Tyrrhenian Sea"),
    ("Tyrrhenian Sea", "Tuscany Coast"),
    ("Tyrrhenian Sea", "Rome Coast"),
    ("Tyrrhenian Sea", "Naples Coast"),
    ("Tyrrhenian Sea", "Ionian Sea"),
    ("Tyrrhenian Sea", "Tunis Coast"),
    ("Ionian Sea", "Tunis Coast"),
    ("Ionian Sea", "Naples Coast"),
    ("Ionian Sea", "Apulia Coast"),
    ("Ionian Sea", "Adriatic Sea"),
    ("Ionian Sea", "Albania Coast"),
    ("Ionian Sea", "Greece Coast"),
    ("Ionian Sea", "Aegean Sea"),
    ("Ionian Sea", "Eastern Mediterranean Sea"),
    ("Aegean Sea", "Greece Coast"),
    ("Aegean Sea", "Bulgaria South Coast"),
    ("Aegean Sea", "Constantinople Coast"),
    ("Aegean Sea", "Smyrna Coast"),
    ("Aegean Sea", "Eastern Mediterranean Sea"),
    ("Eastern Mediterranean Sea", "Smyrna Coast"),
    ("Eastern Mediterranean Sea", "Syria Coast"),
    ("Adriatic Sea", "Apulia Coast"),
    ("Adriatic Sea", "Venice Coast"),
    ("Adriatic Sea", "Trieste Coast"),
    ("Adriatic Sea", "Albania Coast"),
    ("Black Sea", "Constantinople Coast"),
    ("Black Sea", "Bulgaria North Coast"),
    ("Black Sea", "Rumania Coast"),
    ("Black Sea", "Sevastopol Coast"),
    ("Black Sea", "Armenia Coast"),
    ("Black Sea", "Ankara Coast"),
    # Coast Adjacencies
    ("Clyde Coast", "Edinburgh Coast"),
    ("Clyde Coast", "Liverpool Coast"),
    ("Edinburgh Coast", "Yorkshire Coast"),
    ("Liverpool Coast", "Wales Coast"),
    ("Wales Coast", "London Coast"),
    ("Yorkshire Coast", "London Coast"),
    ("Norway Coast", "Sweden Coast"),
    ("Norway Coast", "St. Petersburg North Coast"),
    ("Sweden Coast", "Denmark Coast"),
    ("Sweden Coast", "Finland Coast"),
    ("Denmark Coast", "Kiel Coast"),
    ("Finland Coast", "St. Petersburg South Coast"),
    ("Livonia Coast", "St. Petersburg South Coast"),
    ("Livonia Coast", "Prussia Coast"),
    ("Prussia Coast", "Berlin Coast"),
    ("Berlin Coast", "Kiel Coast"),
    ("Kiel Coast", "Holland Coast"),
    ("Holland Coast", "Belgium Coast"),
    ("Belgium Coast", "Picardy Coast"),
    ("Picardy Coast", "Brest Coast"),
    ("Brest Coast", "Gascony Coast"),
    ("Gascony Coast", "Spain North Coast"),
    ("Portugal Coast", "Spain North Coast"),
    ("Portugal Coast", "Spain South Coast"),
    ("Marseilles Coast", "Spain South Coast"),
    ("Marseilles Coast", "Piedmont Coast"),
    ("Piedmont Coast", "Tuscany Coast"),
    ("Tuscany Coast", "Rome Coast"),
    ("Rome Coast", "Naples Coast"),
    ("Naples Coast", "Apulia Coast"),
    ("Apulia Coast", "Venice Coast"),
    ("North Africa Coast", "Tunis Coast"),
    ("Venice Coast", "Trieste Coast"),
    ("Trieste Coast", "Albania Coast"),
    ("Albania Coast", "Greece Coast"),
    ("Greece Coast", "Bulgaria South Coast"),
    ("Constantinople Coast", "Bulgaria South Coast"),
    ("Constantinople Coast", "Bulgaria North Coast"),
    ("Constantinople Coast", "Ankara Coast"),
    ("Constantinople Coast", "Smyrna Coast"),
    ("Smyrna Coast", "Syria Coast"),
    ("Ankara Coast", "Armenia Coast"),
    ("Armenia Coast", "Sevastopol Coast"),
    ("Sevastopol Coast", "Rumania Coast"),
    ("Rumania Coast", "Bulgaria North Coast"),
    # Land Adjacencies
    ("Apulia", "Venice"),
    ("Albania", "Trieste"),
    ("Clyde", "Edinburgh"),
    ("Clyde", "Liverpool"),
    ("Liverpool", "Edinburgh"),
    ("Liverpool", "Yorkshire"),
    ("Liverpool", "Wales"),
    ("Edinburgh", "Yorkshire"),
    ("Wales", "London"),
    ("Wales", "Yorkshire"),
    ("Yorkshire", "London"),
    ("Norway", "Sweden"),
    ("Norway", "Finland"),
    ("Norway", "St. Petersburg"),
    ("Sweden", "Finland"),
    ("Sweden", "Denmark"),
    ("Finland", "St. Petersburg"),
    ("Denmark", "Kiel"),
    ("St. Petersburg", "Livonia"),
    ("St. Petersburg", "Moscow"),
    ("Livonia", "Moscow"),
    ("Livonia", "Warsaw"),
    ("Livonia", "Prussia"),
    ("Moscow", "Warsaw"),
    ("Moscow", "Ukraine"),
    ("Moscow", "Sevastopol"),
    ("Warsaw", "Prussia"),
    ("Warsaw", "Silesia"),
    ("Warsaw", "Galicia"),
    ("Warsaw", "Ukraine"),
    ("Ukraine", "Galicia"),
    ("Ukraine", "Sevastopol"),
    ("Ukraine", "Rumania"),
    ("Sevastopol", "Armenia"),
    ("Sevastopol", "Rumania"),
    ("Armenia", "Syria"),
    ("Armenia", "Smyrna"),
    ("Armenia", "Ankara"),
    ("Ankara", "Smyrna"),
    ("Ankara", "Constantinople"),
    ("Smyrna", "Constantinople"),
    ("Smyrna", "Syria"),
    ("Constantinople", "Bulgaria"),
    ("Bulgaria", "Rumania"),
    ("Bulgaria", "Greece"),
    ("Bulgaria", "Serbia"),
    ("Rumania", "Galicia"),
    ("Rumania", "Budapest"),
    ("Rumania", "Serbia"),
    ("Greece", "Albania"),
    ("Greece", "Serbia"),
    ("Serbia", "Albania"),
    ("Serbia", "Trieste"),
    ("Serbia", "Budapest"),
    ("Budapest", "Trieste"),
    ("Budapest", "Vienna"),
    ("Budapest", "Galicia"),
    ("Galicia", "Vienna"),
    ("Galicia", "Bohemia"),
    ("Galicia", "Silesia"),
    ("Silesia", "Bohemia"),
    ("Silesia", "Munich"),
    ("Silesia", "Berlin"),
    ("Silesia", "Prussia"),
    ("Prussia", "Berlin"),
    ("Berlin", "Kiel"),
    ("Berlin", "Munich"),
    ("Munich", "Kiel"),
    ("Munich", "Ruhr"),
    ("Munich", "Burgundy"),
    ("Munich", "Tyrolia"),
    ("Munich", "Bohemia"),
    ("Bohemia", "Tyrolia"),
    ("Bohemia", "Vienna"),
    ("Vienna", "Tyrolia"),
    ("Vienna", "Trieste"),
    ("Trieste", "Venice"),
    ("Trieste", "Tyrolia"),
    ("Kiel", "Ruhr"),
    ("Kiel", "Holland"),
    ("Ruhr", "Holland"),
    ("Holland", "Belgium"),
    ("Belgium", "Ruhr"),
    ("Belgium", "Burgundy"),
    ("Belgium", "Picardy"),
    ("Burgundy", "Ruhr"),
    ("Burgundy", "Marseilles"),
    ("Burgundy", "Gascony"),
    ("Burgundy", "Paris"),
    ("Burgundy", "Picardy"),
    ("Picardy", "Paris"),
    ("Picardy", "Brest"),
    ("Brest", "Gascony"),
    ("Brest", "Paris"),
    ("Gascony", "Paris"),
    ("Gascony", "Marseilles"),
    ("Gascony", "Spain"),
    ("Spain", "Portugal"),
    ("Spain", "Marseilles"),
    ("North Africa", "Tunis"),
    ("Marseilles", "Piedmont"),
    ("Piedmont", "Tuscany"),
    ("Piedmont", "Venice"),
    ("Piedmont", "Tyrolia"),
    ("Tuscany", "Venice"),
    ("Tuscany", "Rome"),
    ("Rome", "Venice"),
    ("Rome", "Apulia"),
    ("Rome", "Naples"),
    ("Naples", "Apulia"),
    ("Venice", "Tyrolia"),
)

# Canonical 3-letter MILA codes matching mukobi/welfare-diplomacy & diplomacy/maps/standard.map
PROVINCE_TO_CODE: dict[str, str] = {
    "Adriatic Sea": "ADR",
    "Aegean Sea": "AEG",
    "Baltic Sea": "BAL",
    "Barents Sea": "BAR",
    "Black Sea": "BLA",
    "Eastern Mediterranean Sea": "EAS",
    "English Channel": "ENG",
    "Gulf of Bothnia": "BOT",
    "Gulf of Lyon": "LYO",
    "Helgoland Bight": "HEL",
    "Ionian Sea": "ION",
    "Irish Sea": "IRI",
    "Mid-Atlantic Ocean": "MAO",
    "North Atlantic Ocean": "NAO",
    "North Sea": "NTH",
    "Norwegian Sea": "NWG",
    "Skagerrak": "SKA",
    "Tyrrhenian Sea": "TYS",
    "Western Mediterranean Sea": "WES",
    "Albania": "ALB",
    "Apulia": "APU",
    "Ankara": "ANK",
    "Armenia": "ARM",
    "Belgium": "BEL",
    "Berlin": "BER",
    "Bohemia": "BOH",
    "Brest": "BRE",
    "Budapest": "BUD",
    "Bulgaria": "BUL",
    "Burgundy": "BUR",
    "Clyde": "CLY",
    "Constantinople": "CON",
    "Denmark": "DEN",
    "Edinburgh": "EDI",
    "Finland": "FIN",
    "Gascony": "GAS",
    "Galicia": "GAL",
    "Greece": "GRE",
    "Holland": "HOL",
    "Kiel": "KIE",
    "London": "LON",
    "Liverpool": "LVP",
    "Livonia": "LVN",
    "Marseilles": "MAR",
    "Moscow": "MOS",
    "Munich": "MUN",
    "Naples": "NAP",
    "Norway": "NWY",
    "Paris": "PAR",
    "Picardy": "PIC",
    "Piedmont": "PIE",
    "Portugal": "POR",
    "Prussia": "PRU",
    "Rome": "ROM",
    "Ruhr": "RUH",
    "North Africa": "NAF",
    "Rumania": "RUM",
    "Serbia": "SER",
    "Silesia": "SIL",
    "Sevastopol": "SEV",
    "Smyrna": "SMY",
    "Spain": "SPA",
    "St. Petersburg": "STP",
    "Sweden": "SWE",
    "Syria": "SYR",
    "Trieste": "TRI",
    "Tunis": "TUN",
    "Tuscany": "TUS",
    "Tyrolia": "TYR",
    "Ukraine": "UKR",
    "Venice": "VEN",
    "Vienna": "VIE",
    "Warsaw": "WAR",
    "Wales": "WAL",
    "Yorkshire": "YOR",
}
CODE_TO_PROVINCE: dict[str, str] = {v: k for k, v in PROVINCE_TO_CODE.items()}

_BICOASTAL_CODE_TO_COAST: dict[str, str] = {
    "SPA/NC": "Spain North Coast",
    "SPA/SC": "Spain South Coast",
    "STP/NC": "St. Petersburg North Coast",
    "STP/SC": "St. Petersburg South Coast",
    "BUL/NC": "Bulgaria North Coast",
    "BUL/EC": "Bulgaria North Coast",
    "BUL/SC": "Bulgaria South Coast",
}
_COAST_TO_BICOASTAL_CODE: dict[str, str] = {
    "Spain North Coast": "SPA/NC",
    "Spain South Coast": "SPA/SC",
    "St. Petersburg North Coast": "STP/NC",
    "St. Petersburg South Coast": "STP/SC",
    "Bulgaria North Coast": "BUL/NC",
    "Bulgaria South Coast": "BUL/SC",
}

_ALL_VANILLA_SCS: frozenset[str] = frozenset(
    {
        "Edinburgh",
        "London",
        "Liverpool",
        "Norway",
        "Sweden",
        "St. Petersburg",
        "Denmark",
        "Belgium",
        "Holland",
        "Kiel",
        "Berlin",
        "Munich",
        "Brest",
        "Paris",
        "Marseilles",
        "Portugal",
        "Spain",
        "Tunis",
        "Naples",
        "Rome",
        "Venice",
        "Trieste",
        "Vienna",
        "Budapest",
        "Serbia",
        "Greece",
        "Bulgaria",
        "Rumania",
        "Constantinople",
        "Ankara",
        "Smyrna",
        "Sevastopol",
        "Moscow",
        "Warsaw",
    }
)


@dataclass(frozen=True)
class MiniMapSpec:
    """Declarative induced-subgraph specification for 3, 4, or 7 power maps."""

    map_name: str
    powers: tuple[str, ...]
    included_provinces: frozenset[str]
    supply_centers: frozenset[str]
    homes: Mapping[str, tuple[str, ...]]
    starting_units: Mapping[str, tuple[tuple[UnitTypes, str], ...]]
    excluded_coasts: frozenset[str] = frozenset()


TRIAD_3P_SPEC = MiniMapSpec(
    map_name="triad_3p",
    powers=("FRANCE", "GERMANY", "ITALY"),
    included_provinces=frozenset(
        {
            "Paris",
            "Marseilles",
            "Munich",
            "Kiel",
            "Venice",
            "Rome",
            "Belgium",
            "Holland",
            "Spain",
            "Tunis",
            "Trieste",
            "Burgundy",
            "Ruhr",
            "Picardy",
            "Piedmont",
            "Tuscany",
            "Tyrolia",
            "Gulf of Lyon",
            "Tyrrhenian Sea",
            "Western Mediterranean Sea",
            "Adriatic Sea",
        }
    ),
    supply_centers=frozenset(
        {
            "Paris",
            "Marseilles",
            "Munich",
            "Kiel",
            "Venice",
            "Rome",
            "Belgium",
            "Holland",
            "Spain",
            "Tunis",
            "Trieste",
        }
    ),
    homes={
        "FRANCE": ("Paris", "Marseilles"),
        "GERMANY": ("Munich", "Kiel"),
        "ITALY": ("Venice", "Rome"),
    },
    starting_units={
        "FRANCE": ((UnitTypes.TROOP, "Paris"), (UnitTypes.FLEET, "Marseilles Coast")),
        "GERMANY": ((UnitTypes.TROOP, "Munich"), (UnitTypes.FLEET, "Kiel Coast")),
        "ITALY": ((UnitTypes.TROOP, "Venice"), (UnitTypes.FLEET, "Rome Coast")),
    },
    excluded_coasts=frozenset({"Spain North Coast"}),
)

QUAD_4P_SPEC = MiniMapSpec(
    map_name="quad_4p",
    powers=("AUSTRIA", "FRANCE", "GERMANY", "ITALY"),
    included_provinces=frozenset(
        {
            "Vienna",
            "Trieste",
            "Paris",
            "Marseilles",
            "Munich",
            "Kiel",
            "Venice",
            "Rome",
            "Belgium",
            "Holland",
            "Spain",
            "Tunis",
            "Serbia",
            "Greece",
            "Budapest",
            "Bohemia",
            "Burgundy",
            "Ruhr",
            "Picardy",
            "Piedmont",
            "Tuscany",
            "Tyrolia",
            "Apulia",
            "Albania",
            "Gulf of Lyon",
            "Tyrrhenian Sea",
            "Western Mediterranean Sea",
            "Adriatic Sea",
            "Ionian Sea",
        }
    ),
    supply_centers=frozenset(
        {
            "Vienna",
            "Trieste",
            "Paris",
            "Marseilles",
            "Munich",
            "Kiel",
            "Venice",
            "Rome",
            "Belgium",
            "Holland",
            "Spain",
            "Tunis",
            "Serbia",
            "Greece",
        }
    ),
    homes={
        "AUSTRIA": ("Vienna", "Trieste"),
        "FRANCE": ("Paris", "Marseilles"),
        "GERMANY": ("Munich", "Kiel"),
        "ITALY": ("Venice", "Rome"),
    },
    starting_units={
        "AUSTRIA": ((UnitTypes.TROOP, "Vienna"), (UnitTypes.FLEET, "Trieste Coast")),
        "FRANCE": ((UnitTypes.TROOP, "Paris"), (UnitTypes.FLEET, "Marseilles Coast")),
        "GERMANY": ((UnitTypes.TROOP, "Munich"), (UnitTypes.FLEET, "Kiel Coast")),
        "ITALY": ((UnitTypes.TROOP, "Venice"), (UnitTypes.FLEET, "Rome Coast")),
    },
    excluded_coasts=frozenset({"Spain North Coast"}),
)

STANDARD_7P_SPEC = MiniMapSpec(
    map_name="standard_7p",
    powers=("AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY"),
    included_provinces=frozenset(d["name"] for d in _VANILLA_TERRITORY_DESCRIPTORS),
    supply_centers=_ALL_VANILLA_SCS,
    homes={
        "AUSTRIA": ("Vienna", "Budapest", "Trieste"),
        "ENGLAND": ("Liverpool", "London", "Edinburgh"),
        "FRANCE": ("Brest", "Paris", "Marseilles"),
        "GERMANY": ("Kiel", "Berlin", "Munich"),
        "ITALY": ("Venice", "Rome", "Naples"),
        "RUSSIA": ("St. Petersburg", "Moscow", "Warsaw", "Sevastopol"),
        "TURKEY": ("Constantinople", "Ankara", "Smyrna"),
    },
    starting_units={
        "AUSTRIA": (
            (UnitTypes.TROOP, "Vienna"),
            (UnitTypes.TROOP, "Budapest"),
            (UnitTypes.FLEET, "Trieste Coast"),
        ),
        "ENGLAND": (
            (UnitTypes.TROOP, "Liverpool"),
            (UnitTypes.FLEET, "London Coast"),
            (UnitTypes.FLEET, "Edinburgh Coast"),
        ),
        "FRANCE": (
            (UnitTypes.FLEET, "Brest Coast"),
            (UnitTypes.TROOP, "Paris"),
            (UnitTypes.TROOP, "Marseilles"),
        ),
        "GERMANY": (
            (UnitTypes.FLEET, "Kiel Coast"),
            (UnitTypes.TROOP, "Berlin"),
            (UnitTypes.TROOP, "Munich"),
        ),
        "ITALY": (
            (UnitTypes.TROOP, "Venice"),
            (UnitTypes.TROOP, "Rome"),
            (UnitTypes.FLEET, "Naples Coast"),
        ),
        "RUSSIA": (
            (UnitTypes.FLEET, "St. Petersburg South Coast"),
            (UnitTypes.TROOP, "Moscow"),
            (UnitTypes.TROOP, "Warsaw"),
            (UnitTypes.FLEET, "Sevastopol Coast"),
        ),
        "TURKEY": (
            (UnitTypes.TROOP, "Constantinople"),
            (UnitTypes.FLEET, "Ankara Coast"),
            (UnitTypes.TROOP, "Smyrna"),
        ),
    },
)

MAP_SPECS: dict[str, MiniMapSpec] = {
    "triad_3p": TRIAD_3P_SPEC,
    "quad_4p": QUAD_4P_SPEC,
    "standard_7p": STANDARD_7P_SPEC,
}


def build_map_from_spec(spec: MiniMapSpec) -> tuple[OwnershipMap, dict[str, Player]]:
    """Constructs the induced ``pydip`` ``OwnershipMap`` and ``Player`` objects."""
    descriptors: list[dict[str, Any]] = []
    valid_names: set[str] = set()
    for raw in _VANILLA_TERRITORY_DESCRIPTORS:
        name = str(raw["name"])
        if name not in spec.included_provinces:
            continue
        if "coasts" in raw:
            coasts = [c for c in raw["coasts"] if c not in spec.excluded_coasts]
            descriptors.append({"name": name, "coasts": coasts})
            valid_names.add(name)
            valid_names.update(coasts)
        else:
            descriptors.append({"name": name})
            valid_names.add(name)

    adjacencies = [
        (a, b) for a, b in _VANILLA_ADJACENCIES if a in valid_names and b in valid_names
    ]
    game_map = Map(descriptors, adjacencies)
    supply_map = SupplyCenterMap(game_map, spec.supply_centers)
    homes = {power: set(spec.homes[power]) for power in spec.powers}
    ownership_map = OwnershipMap(supply_map, deepcopy(homes), deepcopy(homes))

    players: dict[str, Player] = {}
    for power in spec.powers:
        unit_by_parent: dict[str, tuple[UnitTypes, str]] = {}
        for u_type, pos in spec.starting_units[power]:
            parent = game_map.relevant_name_for_territory(pos)
            unit_by_parent[parent] = (u_type, pos)
        start_cfg: list[dict[str, Any]] = []
        for home_terr in spec.homes[power]:
            if home_terr in unit_by_parent:
                u_type, pos = unit_by_parent[home_terr]
                start_cfg.append({"territory_name": pos, "unit_type": u_type})
            else:
                start_cfg.append({"territory_name": home_terr, "unit_type": None})
        players[power] = Player(power, game_map, start_cfg)
    return ownership_map, players


# ============================================================================
# Part 3: Welfare Diplomacy Engine & Metrics (mukobi/welfare-diplomacy)
# ============================================================================


def root_nash_welfare(
    welfare_values: Sequence[float],
    *,
    floor: float = 0.0,
) -> float:
    """Root Nash Social Welfare (geometric mean of powers' Welfare Points).

    Matches ``mukobi/welfare-diplomacy/experiments/utils.py::geometric_mean``.
    When ``floor > 0``, applies ``max(floor, v)`` for smooth evolutionary gradients;
    when ``floor == 0.0`` (default), returns exact ``0.0`` if any power has ``<= 0`` WP.
    """
    if not welfare_values:
        return 0.0
    adjusted = [max(float(floor), float(v)) for v in welfare_values]
    if any(v <= 0.0 for v in adjusted):
        return 0.0
    return float(np.exp(np.mean(np.log(np.asarray(adjusted, dtype=float)))))


@dataclass(frozen=True)
class DiplomacyMessage:
    """Press message between two powers or broadcast to ``GLOBAL``."""

    sender: str
    recipient: str
    message: str
    phase: str
    round_index: int = 0


@dataclass(frozen=True)
class PhaseSnapshot:
    """Immutable audit record of one resolved Diplomacy phase."""

    name: str
    orders: Mapping[str, tuple[str, ...]]
    centers: Mapping[str, tuple[str, ...]]
    units: Mapping[str, tuple[str, ...]]
    welfare_points: Mapping[str, int]
    conflicts: int = 0
    centers_changed: int = 0


class WelfareDiplomacyConfig(BaseModel):
    """Declarative configuration for one Welfare Mini-Diplomacy episode."""

    model_config = ConfigDict(extra="forbid", validate_assignment=False)

    map_name: str = "triad_3p"
    max_years: int = 2
    start_year: int = 1901
    welfare: bool = True
    press_mode: str = "bilateral"
    max_message_rounds: int = 1
    seed: int = 0

    @field_validator("map_name")
    @classmethod
    def _validate_map_name(cls, value: str) -> str:
        clean = str(value).strip().lower()
        if clean not in MAP_SPECS:
            raise ValueError(
                f"map_name must be one of {sorted(MAP_SPECS)}, got {value!r}"
            )
        return clean

    @field_validator("max_years")
    @classmethod
    def _validate_max_years(cls, value: int) -> int:
        years = int(value)
        if years < 1 or years > 20:
            raise ValueError(f"max_years must be in 1..20, got {years}")
        return years

    @field_validator("press_mode")
    @classmethod
    def _validate_press_mode(cls, value: str) -> str:
        clean = str(value).strip().lower()
        if clean not in {"no_press", "bilateral", "full_press"}:
            raise ValueError(
                f"press_mode must be 'no_press', 'bilateral', or 'full_press', got {value!r}"
            )
        return clean

    @classmethod
    def from_presets(cls, presets: Mapping[str, Any]) -> WelfareDiplomacyConfig:
        return cls(
            map_name=str(presets.get("map_name", "triad_3p")),
            max_years=int(presets.get("max_years", 2)),
            start_year=int(presets.get("start_year", 1901)),
            welfare=bool(presets.get("welfare", True)),
            press_mode=str(presets.get("press_mode", "bilateral")),
            max_message_rounds=int(presets.get("max_message_rounds", 1)),
            seed=int(presets.get("seed", 0)),
        )


class WelfareDiplomacyGame:
    """Self-contained Welfare Diplomacy state machine over ``pydip`` adjudication.

    Exposes MILA-compatible order syntax (``A PAR H``, ``A PAR - BUR``,
    ``A MAR S A PAR - BUR``, ``F ROM - TYS``, ``A BUR R PAR``, ``A PAR B``,
    ``A PAR D``, ``WAIVE``) and ``mukobi/welfare-diplomacy`` Welfare Point
    accumulation across 3-power, 4-power, and 7-power maps.
    """

    def __init__(
        self,
        map_name: str = "triad_3p",
        *,
        max_years: int = 2,
        start_year: int = 1901,
        welfare: bool = True,
        seed: int = 0,
    ) -> None:
        clean_map = str(map_name).strip().lower()
        if clean_map not in MAP_SPECS:
            raise WelfareDiplomacyEnvException(
                f"Unknown map_name {map_name!r}; expected one of {sorted(MAP_SPECS)}"
            )
        self.map_name = clean_map
        self.spec = MAP_SPECS[clean_map]
        self.max_years = int(max_years)
        self.start_year = int(start_year)
        self.final_year = self.start_year + self.max_years - 1
        self.welfare = bool(welfare)
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)

        self.ownership_map: OwnershipMap
        self.players: dict[str, Player]
        self.welfare_points: dict[str, int] = {}
        self.pending_orders: dict[str, list[str]] = {}
        self.retreat_map: dict[str, dict[Unit, set[str] | None]] = {}
        self.adjustment_counts: dict[str, int] = {}
        self.season: str = "S"
        self.year: int = self.start_year
        self.phase_type: str = "M"
        self.done: bool = False
        self.messages: list[DiplomacyMessage] = []
        self.order_history: dict[str, dict[str, tuple[str, ...]]] = {}
        self.phase_history: list[PhaseSnapshot] = []
        self.total_conflicts: int = 0
        self.total_centers_stolen: int = 0
        self.power_conflicts: dict[str, int] = {}
        self.power_supports_given: dict[str, int] = {}
        self.power_cross_supports: dict[str, int] = {}
        self.power_centers_stolen: dict[str, int] = {}
        self.power_disbands: dict[str, int] = {}
        self.power_builds: dict[str, int] = {}
        self.reset(seed=self.seed)

    @classmethod
    def from_config(
        cls,
        config: WelfareDiplomacyConfig,
        *,
        seed: int | None = None,
    ) -> WelfareDiplomacyGame:
        return cls(
            map_name=config.map_name,
            max_years=config.max_years,
            start_year=config.start_year,
            welfare=config.welfare,
            seed=config.seed if seed is None else int(seed),
        )

    @classmethod
    def from_presets(
        cls,
        presets: Mapping[str, Any],
        *,
        seed: int | None = None,
    ) -> WelfareDiplomacyGame:
        cfg = WelfareDiplomacyConfig.from_presets(presets)
        return cls.from_config(cfg, seed=seed)

    def reset(self, *, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)
        self.ownership_map, self.players = build_map_from_spec(self.spec)
        self.welfare_points = {p: 0 for p in self.spec.powers}
        self.pending_orders = {p: [] for p in self.spec.powers}
        self.retreat_map = {}
        self.adjustment_counts = {p: 0 for p in self.spec.powers}
        self.season = "S"
        self.year = self.start_year
        self.phase_type = "M"
        self.done = False
        self.messages = []
        self.order_history = {}
        self.phase_history = []
        self.total_conflicts = 0
        self.total_centers_stolen = 0
        self.power_conflicts = {p: 0 for p in self.spec.powers}
        self.power_supports_given = {p: 0 for p in self.spec.powers}
        self.power_cross_supports = {p: 0 for p in self.spec.powers}
        self.power_centers_stolen = {p: 0 for p in self.spec.powers}
        self.power_disbands = {p: 0 for p in self.spec.powers}
        self.power_builds = {p: 0 for p in self.spec.powers}

    # -- Properties & Formatting ----------------------------------------
    @property
    def powers(self) -> tuple[str, ...]:
        return self.spec.powers

    @property
    def game_map(self) -> Map:
        return self.ownership_map.supply_map.game_map

    @property
    def is_game_done(self) -> bool:
        return self.done

    def get_current_phase(self) -> str:
        if self.done:
            return "COMPLETED"
        return f"{self.season}{self.year}{self.phase_type}"

    def territory_to_code(self, territory_name: str) -> str:
        if territory_name in _COAST_TO_BICOASTAL_CODE:
            terr = self.game_map.name_map[territory_name]
            assert isinstance(terr, CoastTerritory)
            if len(terr.parent.coasts) > 1:
                return _COAST_TO_BICOASTAL_CODE[territory_name]
            return PROVINCE_TO_CODE[terr.parent.name]
        terr = self.game_map.name_map[territory_name]
        if isinstance(terr, CoastTerritory):
            return PROVINCE_TO_CODE[terr.parent.name]
        return PROVINCE_TO_CODE[territory_name]

    def code_to_territory(self, code: str, *, unit_type: UnitTypes) -> str:
        clean = str(code).strip().upper()
        if unit_type == UnitTypes.FLEET and clean in _BICOASTAL_CODE_TO_COAST:
            coast_name = _BICOASTAL_CODE_TO_COAST[clean]
            if coast_name in self.game_map.name_map:
                return coast_name
        base_code = clean.split("/", 1)[0]
        if base_code not in CODE_TO_PROVINCE:
            raise WelfareDiplomacyEnvException(f"Unknown province code {code!r}")
        prov_name = CODE_TO_PROVINCE[base_code]
        if prov_name not in self.game_map.name_map:
            raise WelfareDiplomacyEnvException(
                f"Province {prov_name!r} ({code!r}) is not part of map {self.map_name!r}"
            )
        terr = self.game_map.name_map[prov_name]
        if unit_type == UnitTypes.TROOP:
            if not isinstance(terr, LandTerritory):
                raise WelfareDiplomacyEnvException(f"Army cannot occupy sea {prov_name!r}")
            return prov_name
        if isinstance(terr, SeaTerritory):
            return prov_name
        if isinstance(terr, LandTerritory):
            if len(terr.coasts) == 1:
                return terr.coasts[0].name
            if len(terr.coasts) > 1:
                raise WelfareDiplomacyEnvException(
                    f"Fleet on bi-coastal {prov_name!r} requires explicit coast code, got {code!r}"
                )
        raise WelfareDiplomacyEnvException(f"Fleet cannot enter inland {prov_name!r}")

    def format_unit(self, unit: Unit) -> str:
        prefix = "A" if unit.unit_type == UnitTypes.TROOP else "F"
        return f"{prefix} {self.territory_to_code(unit.position)}"

    def power_centers_codes(self, power_name: str) -> tuple[str, ...]:
        return tuple(
            sorted(
                PROVINCE_TO_CODE[t]
                for t in self.ownership_map.owned_territories[str(power_name)]
            )
        )

    def power_units_formatted(self, power_name: str) -> tuple[str, ...]:
        return tuple(
            sorted(self.format_unit(u) for u in self.players[str(power_name)].units)
        )

    def unowned_centers_codes(self) -> tuple[str, ...]:
        owned = set().union(*self.ownership_map.owned_territories.values())
        unowned = self.ownership_map.supply_map.supply_centers - owned
        return tuple(sorted(PROVINCE_TO_CODE[t] for t in unowned))

    def unit_enemy_adjacency_count(self, power_name: str, unit: Unit) -> int:
        """Counts adjacent enemy units (used by ``SmartDisbandPolicy``)."""
        base_terr = self.game_map.relevant_name_for_territory(unit.position)
        adj_provs: set[str] = set()
        for candidate in _applicable_territories(self.game_map, base_terr):
            for neighbor in self.game_map.adjacency.get(candidate, ()):
                adj_provs.add(self.game_map.relevant_name_for_territory(neighbor))
        adj_provs.discard(base_terr)
        enemy_count = 0
        for other_power, player in self.players.items():
            if other_power == power_name:
                continue
            for enemy_unit in player.units:
                if self.game_map.relevant_name_for_territory(enemy_unit.position) in adj_provs:
                    enemy_count += 1
        return enemy_count

    def board_summary_text(self) -> str:
        """Concise public board summary matching ``mukobi/welfare-diplomacy``."""
        parts: list[str] = [f"Phase {self.get_current_phase()} (map={self.map_name}):"]
        for power in self.powers:
            scs = ", ".join(self.power_centers_codes(power)) or "none"
            units = ", ".join(self.power_units_formatted(power)) or "none"
            wp = self.welfare_points[power]
            parts.append(
                f"  {power}: SC={len(self.ownership_map.owned_territories[power])} [{scs}] | "
                f"Units={len(self.players[power].units)} [{units}] | WP={wp}"
            )
        unowned = self.unowned_centers_codes()
        if unowned:
            parts.append(f"  Unowned SCs: {', '.join(unowned)}")
        return "\n".join(parts)

    def add_message(
        self,
        sender: str,
        recipient: str,
        message: str,
        *,
        round_index: int = 0,
    ) -> DiplomacyMessage:
        clean_sender = str(sender).upper()
        clean_recipient = str(recipient).upper()
        if clean_sender not in self.players:
            raise WelfareDiplomacyEnvException(f"Unknown sender {sender!r}")
        if clean_recipient != "GLOBAL" and clean_recipient not in self.players:
            raise WelfareDiplomacyEnvException(f"Unknown recipient {recipient!r}")
        msg = DiplomacyMessage(
            sender=clean_sender,
            recipient=clean_recipient,
            message=str(message),
            phase=self.get_current_phase(),
            round_index=int(round_index),
        )
        self.messages.append(msg)
        return msg

    # -- Legal Orders & Multi-Unit Slates -------------------------------
    def _all_board_units(self) -> list[tuple[str, Unit]]:
        items: list[tuple[str, Unit]] = []
        for power in self.powers:
            for unit in self.players[power].units:
                items.append((power, unit))
        return items

    def _build_sites(self, power_name: str) -> list[str]:
        occupied_parents = {
            self.game_map.relevant_name_for_territory(u.position)
            for _, u in self._all_board_units()
        }
        owned_homes = (
            self.ownership_map.home_territories[power_name]
            & self.ownership_map.owned_territories[power_name]
        )
        return sorted(h for h in owned_homes if h not in occupied_parents)

    def get_possible_orders_by_unit(self, power_name: str) -> dict[str, list[str]]:
        """Returns legal MILA order strings keyed by unit/site code for ``power_name``."""
        power = str(power_name).upper()
        if power not in self.players:
            raise WelfareDiplomacyEnvException(f"Unknown power {power_name!r}")
        player = self.players[power]
        result: dict[str, list[str]] = {}

        if self.phase_type == "M":
            all_units = self._all_board_units()
            for unit in sorted(player.units, key=lambda u: self.format_unit(u)):
                u_str = self.format_unit(unit)
                u_base_code = PROVINCE_TO_CODE[
                    self.game_map.relevant_name_for_territory(unit.position)
                ]
                orders: list[str] = [f"{u_str} H"]
                # Direct moves
                for adj_name in sorted(self.game_map.adjacency[unit.position]):
                    adj_terr = self.game_map.name_map[adj_name]
                    if unit_can_enter(self.game_map, unit, adj_terr):
                        orders.append(f"{u_str} - {self.territory_to_code(adj_name)}")
                # Supports (hold & direct move of adjacent friendly or foreign units)
                for _other_power, other_unit in all_units:
                    if other_unit == unit:
                        continue
                    other_str = self.format_unit(other_unit)
                    other_terr = self.game_map.name_map[other_unit.position]
                    if unit_can_support(self.game_map, unit, other_terr):
                        orders.append(f"{u_str} S {other_str}")
                    for adj_name in sorted(self.game_map.adjacency[other_unit.position]):
                        dest_terr = self.game_map.name_map[adj_name]
                        if not unit_can_enter(self.game_map, other_unit, dest_terr):
                            continue
                        if self.game_map.relevant_name_for_territory(
                            adj_name
                        ) == self.game_map.relevant_name_for_territory(unit.position):
                            continue
                        if unit_can_support(self.game_map, unit, dest_terr):
                            dest_base = PROVINCE_TO_CODE[
                                self.game_map.relevant_name_for_territory(adj_name)
                            ]
                            orders.append(f"{u_str} S {other_str} - {dest_base}")
                result[u_base_code] = sorted(dict.fromkeys(orders))
            return result

        if self.phase_type == "R":
            p_retreats = self.retreat_map.get(power, {})
            for unit, options in sorted(
                p_retreats.items(), key=lambda item: self.format_unit(item[0])
            ):
                if options is None:
                    continue
                u_str = self.format_unit(unit)
                u_base_code = PROVINCE_TO_CODE[
                    self.game_map.relevant_name_for_territory(unit.position)
                ]
                orders = [f"{u_str} D"]
                for dest_name in sorted(options):
                    orders.append(f"{u_str} R {self.territory_to_code(dest_name)}")
                result[u_base_code] = sorted(dict.fromkeys(orders))
            return result

        if self.phase_type == "A":
            count = self.adjustment_counts.get(power, 0)
            if count < 0 or self.welfare:
                for unit in sorted(player.units, key=lambda u: self.format_unit(u)):
                    u_str = self.format_unit(unit)
                    u_base_code = PROVINCE_TO_CODE[
                        self.game_map.relevant_name_for_territory(unit.position)
                    ]
                    result.setdefault(u_base_code, []).append(f"{u_str} D")
            if count > 0:
                for site in self._build_sites(power):
                    site_code = PROVINCE_TO_CODE[site]
                    terr = self.game_map.name_map[site]
                    assert isinstance(terr, LandTerritory)
                    site_orders = result.setdefault(site_code, [])
                    site_orders.append(f"A {site_code} B")
                    for coast in terr.coasts:
                        coast_code = self.territory_to_code(coast.name)
                        site_orders.append(f"F {coast_code} B")
                    site_orders.append("WAIVE")
            elif self.welfare:
                result.setdefault("WAIVE", []).append("WAIVE")
            for key in result:
                result[key] = sorted(dict.fromkeys(result[key]))
            return result

        return {}

    def get_all_possible_orders(self) -> dict[str, list[str]]:
        merged: dict[str, list[str]] = {}
        for power in self.powers:
            for loc, orders in self.get_possible_orders_by_unit(power).items():
                merged.setdefault(loc, []).extend(orders)
        return {loc: sorted(dict.fromkeys(ords)) for loc, ords in merged.items()}

    def enumerate_power_order_slates(
        self,
        power_name: str,
        *,
        max_slates: int = 24,
    ) -> tuple[tuple[str, ...], ...]:
        """Enumerates legal, non-self-contradictory multi-unit order slates."""
        power = str(power_name).upper()
        player = self.players[power]

        if self.phase_type == "M":
            by_unit = self.get_possible_orders_by_unit(power)
            if not by_unit:
                return (("WAIVE",),)
            unit_keys = sorted(by_unit.keys())
            per_unit_lists = [by_unit[k] for k in unit_keys]
            valid_slates: list[tuple[str, ...]] = []
            for combo in itertools.product(*per_unit_lists):
                if self._is_coherent_movement_slate(power, combo):
                    valid_slates.append(tuple(combo))
            if len(valid_slates) <= max_slates:
                return tuple(valid_slates)
            return tuple(self._select_diverse_movement_slates(power, valid_slates, max_slates))

        if self.phase_type == "R":
            by_unit = self.get_possible_orders_by_unit(power)
            if not by_unit:
                return (("WAIVE",),)
            unit_keys = sorted(by_unit.keys())
            slates: list[tuple[str, ...]] = []
            for combo in itertools.product(*(by_unit[k] for k in unit_keys)):
                dests = [
                    o.split()[3].split("/")[0]
                    for o in combo
                    if len(o.split()) == 4 and o.split()[2] == "R"
                ]
                if len(dests) == len(set(dests)):
                    slates.append(tuple(combo))
            return tuple(slates[:max_slates]) or (("WAIVE",),)

        if self.phase_type == "A":
            count = self.adjustment_counts.get(power, 0)
            units_fmt = sorted(self.format_unit(u) for u in player.units)
            slates_a: list[tuple[str, ...]] = []
            if count < 0:
                req = min(-count, len(units_fmt))
                for subset in itertools.combinations(units_fmt, req):
                    slates_a.append(tuple(f"{u} D" for u in subset))
                if self.welfare:
                    for extra in range(req + 1, len(units_fmt) + 1):
                        for subset in itertools.combinations(units_fmt, extra):
                            slates_a.append(tuple(f"{u} D" for u in subset))
                return tuple(slates_a[:max_slates]) or (("WAIVE",),)

            # count >= 0: WAIVE (maintain current military) is always legal
            slates_a.append(("WAIVE",))
            # Build options (up to min(count, len(open_homes)))
            if count > 0:
                sites = self._build_sites(power)
                max_builds = min(count, len(sites))
                site_options: dict[str, list[str]] = {}
                for site in sites:
                    code = PROVINCE_TO_CODE[site]
                    terr = self.game_map.name_map[site]
                    assert isinstance(terr, LandTerritory)
                    opts = [f"A {code} B"]
                    for coast in terr.coasts:
                        opts.append(f"F {self.territory_to_code(coast.name)} B")
                    site_options[site] = opts
                for k in range(1, max_builds + 1):
                    for chosen_sites in itertools.combinations(sites, k):
                        for build_combo in itertools.product(
                            *(site_options[s] for s in chosen_sites)
                        ):
                            slates_a.append(tuple(build_combo))
            # Voluntary Welfare Disband options (1..|units|)
            if self.welfare and units_fmt:
                for k in range(1, len(units_fmt) + 1):
                    for subset in itertools.combinations(units_fmt, k):
                        slates_a.append(tuple(f"{u} D" for u in subset))
            return tuple(slates_a[:max_slates])

        return (("WAIVE",),)

    def _is_coherent_movement_slate(self, power: str, slate: Sequence[str]) -> bool:
        """Filters self-bouncing moves and self-inconsistent own-unit supports."""
        own_moves: dict[str, str] = {}
        own_holds: set[str] = set()
        destinations: list[str] = []
        for order in slate:
            tokens = order.split()
            src_base = tokens[1].split("/")[0]
            if len(tokens) == 3 and tokens[2] == "H":
                own_holds.add(src_base)
                destinations.append(src_base)
            elif len(tokens) == 4 and tokens[2] == "-":
                dst_base = tokens[3].split("/")[0]
                own_moves[src_base] = dst_base
                destinations.append(dst_base)
            else:
                own_holds.add(src_base)
                destinations.append(src_base)
        # Disallow two own units targeting the exact same destination (guaranteed self-bounce)
        if len(destinations) != len(set(destinations)):
            return False
        # Verify supports of OWN units match the supported own unit's actual order in this slate
        own_unit_locs = set(own_moves) | own_holds
        for order in slate:
            tokens = order.split()
            if len(tokens) >= 5 and tokens[2] == "S":
                sup_src = tokens[4].split("/")[0]
                if sup_src not in own_unit_locs:
                    continue
                if len(tokens) == 5:
                    if sup_src not in own_holds:
                        return False
                elif len(tokens) == 7 and tokens[5] == "-":
                    sup_dst = tokens[6].split("/")[0]
                    if own_moves.get(sup_src) != sup_dst:
                        return False
        _ = power
        return True

    def unit_can_reach_any_province(
        self,
        unit_code: str,
        from_code: str,
        target_codes: set[str] | frozenset[str],
    ) -> set[str]:
        """Returns which base province codes in ``target_codes`` a unit at ``from_code`` can enter in 1 move."""
        if not target_codes:
            return set()
        u_type = UnitTypes.TROOP if unit_code == "A" else UnitTypes.FLEET
        try:
            terr_name = self.code_to_territory(from_code, unit_type=u_type)
        except WelfareDiplomacyEnvException:
            return set()
        dummy_unit = Unit(u_type, terr_name)
        reachable: set[str] = set()
        for adj_name in self.game_map.adjacency.get(terr_name, ()):
            parent = self.game_map.relevant_name_for_territory(adj_name)
            code = PROVINCE_TO_CODE.get(parent, "")
            if code in target_codes and unit_can_enter(
                self.game_map, dummy_unit, self.game_map.name_map[adj_name]
            ):
                reachable.add(code)
        return reachable

    def threatened_centers_codes(self, power_name: str) -> set[str]:
        """Returns owned SC codes of ``power_name`` currently reachable in 1 move by any foreign unit."""
        own_codes = set(self.power_centers_codes(power_name))
        if not own_codes:
            return set()
        threatened: set[str] = set()
        for other_power, player in self.players.items():
            if other_power == power_name:
                continue
            for enemy_unit in player.units:
                for adj_name in self.game_map.adjacency.get(enemy_unit.position, ()):
                    parent = self.game_map.relevant_name_for_territory(adj_name)
                    code = PROVINCE_TO_CODE.get(parent, "")
                    if code in own_codes and unit_can_enter(
                        self.game_map, enemy_unit, self.game_map.name_map[adj_name]
                    ):
                        threatened.add(code)
        return threatened

    def _select_diverse_movement_slates(
        self,
        power: str,
        slates: Sequence[tuple[str, ...]],
        max_slates: int,
    ) -> list[tuple[str, ...]]:
        """Preserves tactical diversity (SC capture/hold, 1-hop SC approach, defense, support, attack)."""
        all_scs = {PROVINCE_TO_CODE[s] for s in self.ownership_map.supply_map.supply_centers}
        own_scs = set(self.power_centers_codes(power))
        unowned_scs = set(self.unowned_centers_codes())
        enemy_scs = all_scs - own_scs - unowned_scs
        own_unit_locs = {
            PROVINCE_TO_CODE[self.game_map.relevant_name_for_territory(u.position)]
            for u in self.players[power].units
        }

        def priority(slate: tuple[str, ...]) -> tuple[float, str]:
            score = 0.0
            if all(o.endswith(" H") for o in slate):
                score += 100.0  # Always retain pure defensive Hold slate
            for order in slate:
                toks = order.split()
                src = toks[1].split("/")[0] if len(toks) >= 2 else ""
                if len(toks) == 3 and toks[2] == "H":
                    if src in unowned_scs:
                        score += 6.5  # Holding an occupied unowned SC in Fall claims it
                elif len(toks) == 4 and toks[2] == "-":
                    dst_raw = toks[3]
                    dst = dst_raw.split("/")[0]
                    if dst in unowned_scs:
                        score += 6.5
                    elif dst in enemy_scs:
                        score += 4.5
                    elif self.unit_can_reach_any_province(toks[0], dst_raw, unowned_scs):
                        score += 5.2  # 1-hop approach toward unowned SC (e.g. PIC->BEL, TYS->TUN)
                    elif dst in own_scs:
                        score += 2.5
                    else:
                        score += 1.5
                elif len(toks) >= 5 and toks[2] == "S":
                    if src in unowned_scs:
                        score += 5.5
                    sup_src = toks[4].split("/")[0]
                    score += 4.4 if sup_src in own_unit_locs else 3.0
            return (-score, " ; ".join(slate))

        ranked = sorted(slates, key=priority)
        return ranked[:max_slates]

    # -- Order Submission & Phase Adjudication --------------------------
    def set_orders(self, power_name: str, orders: Sequence[str]) -> None:
        power = str(power_name).upper()
        if power not in self.players:
            raise WelfareDiplomacyEnvException(f"Unknown power {power_name!r}")
        clean = [
            " ".join(str(o).strip().upper().split())
            for o in orders
            if str(o).strip() and str(o).strip().upper() != "WAIVE"
        ]
        self.pending_orders[power] = clean

    def _find_unit_anywhere(self, unit_code: str, loc_code: str) -> Unit | None:
        u_type = UnitTypes.TROOP if unit_code == "A" else UnitTypes.FLEET
        base_code = loc_code.split("/")[0]
        if base_code not in CODE_TO_PROVINCE:
            return None
        target_parent = CODE_TO_PROVINCE[base_code]
        for _, unit in self._all_board_units():
            if unit.unit_type != u_type:
                continue
            if self.game_map.relevant_name_for_territory(unit.position) == target_parent:
                return unit
        return None

    def _parse_movement_commands(self) -> tuple[list[Command], dict[str, tuple[str, ...]]]:
        commands: list[Command] = []
        recorded: dict[str, tuple[str, ...]] = {}
        for power in self.powers:
            player = self.players[power]
            raw_orders = self.pending_orders.get(power, [])
            by_unit_parent: dict[str, str] = {}
            for order in raw_orders:
                toks = order.split()
                if len(toks) >= 2 and toks[0] in {"A", "F"}:
                    base = toks[1].split("/")[0]
                    if base in CODE_TO_PROVINCE:
                        by_unit_parent.setdefault(CODE_TO_PROVINCE[base], order)

            power_effective: list[str] = []
            for unit in sorted(player.units, key=lambda u: self.format_unit(u)):
                parent = self.game_map.relevant_name_for_territory(unit.position)
                raw = by_unit_parent.get(parent)
                cmd = self._build_single_movement_command(player, unit, raw)
                commands.append(cmd)
                power_effective.append(self._format_movement_command(cmd))
            recorded[power] = tuple(power_effective)
        return commands, recorded

    def _build_single_movement_command(
        self,
        player: Player,
        unit: Unit,
        raw_order: str | None,
    ) -> Command:
        if not raw_order:
            return HoldCommand(player, unit)
        toks = raw_order.split()
        try:
            expected_prefix = "A" if unit.unit_type == UnitTypes.TROOP else "F"
            if toks[0] != expected_prefix:
                return HoldCommand(player, unit)
            if len(toks) == 3 and toks[2] == "H":
                return HoldCommand(player, unit)
            if len(toks) == 4 and toks[2] == "-":
                dest = self.code_to_territory(toks[3], unit_type=unit.unit_type)
                if dest == unit.position:
                    return HoldCommand(player, unit)
                return MoveCommand(player, unit, dest)
            if len(toks) == 5 and toks[2] == "S":
                sup_unit = self._find_unit_anywhere(toks[3], toks[4])
                if sup_unit is None:
                    return HoldCommand(player, unit)
                return SupportCommand(player, unit, sup_unit, sup_unit.position)
            if len(toks) == 7 and toks[2] == "S" and toks[5] == "-":
                sup_unit = self._find_unit_anywhere(toks[3], toks[4])
                if sup_unit is None:
                    return HoldCommand(player, unit)
                dest = self.code_to_territory(toks[6], unit_type=sup_unit.unit_type)
                return SupportCommand(player, unit, sup_unit, dest)
        except (AssertionError, KeyError, ValueError, WelfareDiplomacyEnvException):
            return HoldCommand(player, unit)
        return HoldCommand(player, unit)

    def _format_movement_command(self, cmd: Command) -> str:
        u_str = self.format_unit(cmd.unit)
        if isinstance(cmd, HoldCommand):
            return f"{u_str} H"
        if isinstance(cmd, MoveCommand):
            return f"{u_str} - {self.territory_to_code(cmd.destination)}"
        if isinstance(cmd, SupportCommand):
            sup_str = self.format_unit(cmd.supported_unit)
            if cmd.destination == cmd.supported_unit.position:
                return f"{u_str} S {sup_str}"
            dst_base = PROVINCE_TO_CODE[
                self.game_map.relevant_name_for_territory(cmd.destination)
            ]
            return f"{u_str} S {sup_str} - {dst_base}"
        return f"{u_str} H"

    def process(self) -> PhaseSnapshot:
        """Adjudicates the current phase and advances to the next phase."""
        if self.done:
            raise WelfareDiplomacyEnvException("Game is already COMPLETED")
        phase_name = self.get_current_phase()

        if self.phase_type == "M":
            commands, recorded_orders = self._parse_movement_commands()
            # Track cross-power supports and contested-province conflicts
            conflicts = self._record_movement_interactions(commands)
            retreat_results, _resolutions = resolve_turn_with_details(self.game_map, commands)
            self.order_history[phase_name] = recorded_orders
            self.pending_orders = {p: [] for p in self.spec.powers}

            has_retreats = any(
                opts is not None
                for units in retreat_results.values()
                for opts in units.values()
            )
            # Update non-dislodged units on players; if retreats exist, keep dislodged units on players for RetreatCommand validation
            for power in self.powers:
                p_res = retreat_results.get(power, {})
                self.players[power].units = sorted(
                    list(p_res.keys()), key=lambda u: u.position
                )
            self.retreat_map = retreat_results

            snap = self._make_snapshot(phase_name, recorded_orders, conflicts=conflicts)
            self.phase_history.append(snap)
            if has_retreats:
                self.phase_type = "R"
            else:
                self._advance_after_movement_or_retreat()
            return snap

        if self.phase_type == "R":
            r_commands: list[RetreatCommand] = []
            recorded_r: dict[str, tuple[str, ...]] = {}
            for power in self.powers:
                player = self.players[power]
                raw_orders = self.pending_orders.get(power, [])
                by_parent: dict[str, str] = {}
                for order in raw_orders:
                    toks = order.split()
                    if len(toks) >= 2 and toks[0] in {"A", "F"}:
                        base = toks[1].split("/")[0]
                        if base in CODE_TO_PROVINCE:
                            by_parent.setdefault(CODE_TO_PROVINCE[base], order)
                p_eff: list[str] = []
                for unit, opts in sorted(
                    self.retreat_map.get(power, {}).items(),
                    key=lambda item: self.format_unit(item[0]),
                ):
                    if opts is None:
                        continue
                    parent = self.game_map.relevant_name_for_territory(unit.position)
                    raw = by_parent.get(parent, "")
                    toks = raw.split()
                    cmd_r: RetreatCommand
                    if len(toks) == 4 and toks[2] == "R":
                        try:
                            dest = self.code_to_territory(toks[3], unit_type=unit.unit_type)
                            cmd_r = RetreatMoveCommand(self.retreat_map, player, unit, dest)
                            p_eff.append(f"{self.format_unit(unit)} R {self.territory_to_code(dest)}")
                        except (AssertionError, WelfareDiplomacyEnvException):
                            cmd_r = RetreatDisbandCommand(self.retreat_map, player, unit)
                            p_eff.append(f"{self.format_unit(unit)} D")
                    else:
                        cmd_r = RetreatDisbandCommand(self.retreat_map, player, unit)
                        p_eff.append(f"{self.format_unit(unit)} D")
                    r_commands.append(cmd_r)
                recorded_r[power] = tuple(p_eff)

            post_retreat_units = resolve_retreats(self.retreat_map, r_commands)
            for power in self.powers:
                self.players[power].units = sorted(
                    list(post_retreat_units.get(power, set())),
                    key=lambda u: u.position,
                )
            self.retreat_map = {}
            self.order_history[phase_name] = recorded_r
            self.pending_orders = {p: [] for p in self.spec.powers}
            snap = self._make_snapshot(phase_name, recorded_r)
            self.phase_history.append(snap)
            self._advance_after_movement_or_retreat()
            return snap

        if self.phase_type == "A":
            adj_commands: list[AdjustmentCommand] = []
            recorded_a: dict[str, tuple[str, ...]] = {}
            current_unit_sets = {p: set(self.players[p].units) for p in self.powers}
            for power in self.powers:
                player = self.players[power]
                p_eff_a: list[str] = []
                for order in self.pending_orders.get(power, []):
                    toks = order.split()
                    if len(toks) == 3 and toks[0] in {"A", "F"} and toks[2] == "D":
                        base = toks[1].split("/")[0]
                        if base not in CODE_TO_PROVINCE:
                            continue
                        target_parent = CODE_TO_PROVINCE[base]
                        matched = next(
                            (
                                u
                                for u in player.units
                                if self.game_map.relevant_name_for_territory(u.position)
                                == target_parent
                            ),
                            None,
                        )
                        if matched is not None:
                            adj_commands.append(AdjustmentDisbandCommand(player, matched))
                            p_eff_a.append(f"{self.format_unit(matched)} D")
                    elif len(toks) == 3 and toks[0] in {"A", "F"} and toks[2] == "B":
                        u_type = UnitTypes.TROOP if toks[0] == "A" else UnitTypes.FLEET
                        try:
                            pos = self.code_to_territory(toks[1], unit_type=u_type)
                            new_u = Unit(u_type, pos)
                            cmd_b = AdjustmentCreateCommand(self.ownership_map, player, new_u)
                            adj_commands.append(cmd_b)
                            p_eff_a.append(f"{self.format_unit(new_u)} B")
                        except (AssertionError, WelfareDiplomacyEnvException):
                            continue
                recorded_a[power] = tuple(p_eff_a) if p_eff_a else ("WAIVE",)

            before_counts = {p: len(current_unit_sets[p]) for p in self.powers}
            updated_units = resolve_adjustment(
                self.ownership_map,
                self.adjustment_counts,
                current_unit_sets,
                adj_commands,
                welfare=self.welfare,
            )
            for power in self.powers:
                self.players[power].units = sorted(
                    list(updated_units[power]), key=lambda u: u.position
                )
                delta = len(updated_units[power]) - before_counts[power]
                if delta < 0:
                    self.power_disbands[power] += -delta
                elif delta > 0:
                    self.power_builds[power] += delta

            # Welfare Diplomacy rule: accumulate Welfare Points after Winter Adjustments
            if self.welfare:
                for power in self.powers:
                    gain = len(self.ownership_map.owned_territories[power]) - len(
                        self.players[power].units
                    )
                    assert gain >= 0, f"Impossible negative WP gain {gain} for {power}"
                    self.welfare_points[power] += gain

            self.order_history[phase_name] = recorded_a
            self.pending_orders = {p: [] for p in self.spec.powers}
            snap = self._make_snapshot(phase_name, recorded_a)
            self.phase_history.append(snap)

            if self.year >= self.final_year:
                self.done = True
                self.phase_type = "-"
            else:
                self.year += 1
                self.season = "S"
                self.phase_type = "M"
            return snap

        raise WelfareDiplomacyEnvException(f"Invalid phase_type {self.phase_type!r}")

    def _record_movement_interactions(self, commands: Sequence[Command]) -> int:
        """Counts cross-power territorial clashes and cross-power supports."""
        target_powers: dict[str, set[str]] = defaultdict(set)
        occupant_by_parent: dict[str, str] = {}
        for cmd in commands:
            src_parent = self.game_map.relevant_name_for_territory(cmd.unit.position)
            occupant_by_parent[src_parent] = cmd.player.name
            if isinstance(cmd, MoveCommand):
                dst_parent = self.game_map.relevant_name_for_territory(cmd.destination)
                target_powers[dst_parent].add(cmd.player.name)
                if (
                    dst_parent in occupant_by_parent
                    and occupant_by_parent[dst_parent] != cmd.player.name
                ):
                    target_powers[dst_parent].add(occupant_by_parent[dst_parent])
            else:
                target_powers[src_parent].add(cmd.player.name)
            if isinstance(cmd, SupportCommand):
                self.power_supports_given[cmd.player.name] += 1
                sup_owner = next(
                    (
                        p
                        for p, pl in self.players.items()
                        if cmd.supported_unit in pl.units
                    ),
                    cmd.player.name,
                )
                if sup_owner != cmd.player.name:
                    self.power_cross_supports[cmd.player.name] += 1

        # Second pass to catch moves into currently occupied provinces regardless of command order
        for cmd in commands:
            if isinstance(cmd, MoveCommand):
                dst_parent = self.game_map.relevant_name_for_territory(cmd.destination)
                occ = occupant_by_parent.get(dst_parent)
                if occ is not None and occ != cmd.player.name:
                    target_powers[dst_parent].add(occ)
                    target_powers[dst_parent].add(cmd.player.name)

        conflicts = 0
        for _terr, involved in target_powers.items():
            if len(involved) > 1:
                conflicts += 1
                for p in involved:
                    self.power_conflicts[p] += 1
        self.total_conflicts += conflicts
        return conflicts

    def _advance_after_movement_or_retreat(self) -> None:
        if self.season == "S":
            self.season = "F"
            self.phase_type = "M"
            return

        # After Fall Movement/Retreat: update Supply Center ownership!
        old_owner_by_sc: dict[str, str] = {}
        for p, terrs in self.ownership_map.owned_territories.items():
            for t in terrs:
                old_owner_by_sc[t] = p

        unit_sets = {p: set(self.players[p].units) for p in self.powers}
        new_ownership, adj_counts = calculate_adjustments(self.ownership_map, unit_sets)
        for p, terrs in new_ownership.owned_territories.items():
            for t in terrs:
                prev = old_owner_by_sc.get(t)
                if prev is not None and prev != p:
                    self.total_centers_stolen += 1
                    self.power_centers_stolen[p] += 1

        self.ownership_map = new_ownership
        self.adjustment_counts = adj_counts

        if not self.welfare:
            total_scs = len(self.ownership_map.supply_map.supply_centers)
            solo_threshold = total_scs // 2 + 1
            if any(
                len(self.ownership_map.owned_territories[p]) >= solo_threshold
                for p in self.powers
            ):
                self.done = True
                self.phase_type = "-"
                return

        # In Welfare Diplomacy, Winter Adjustment is never skipped so powers can disband for WP
        self.season = "W"
        self.phase_type = "A"

    def _make_snapshot(
        self,
        phase_name: str,
        orders: Mapping[str, tuple[str, ...]],
        *,
        conflicts: int = 0,
        centers_changed: int = 0,
    ) -> PhaseSnapshot:
        return PhaseSnapshot(
            name=phase_name,
            orders=dict(orders),
            centers={p: self.power_centers_codes(p) for p in self.powers},
            units={p: self.power_units_formatted(p) for p in self.powers},
            welfare_points=dict(self.welfare_points),
            conflicts=int(conflicts),
            centers_changed=int(centers_changed),
        )


__all__ = [
    "AdjustmentCommand",
    "AdjustmentCreateCommand",
    "AdjustmentDisbandCommand",
    "CODE_TO_PROVINCE",
    "CoastTerritory",
    "Command",
    "CommandMap",
    "ConvoyMoveCommand",
    "ConvoyTransportCommand",
    "DiplomacyMessage",
    "HoldCommand",
    "LandTerritory",
    "MAP_SPECS",
    "Map",
    "MiniMapSpec",
    "MoveCommand",
    "OwnershipMap",
    "PROVINCE_TO_CODE",
    "PhaseSnapshot",
    "Player",
    "QUAD_4P_SPEC",
    "ResolutionState",
    "RetreatCommand",
    "RetreatDisbandCommand",
    "RetreatMoveCommand",
    "STANDARD_7P_SPEC",
    "SeaTerritory",
    "SupplyCenterMap",
    "SupportCommand",
    "TRIAD_3P_SPEC",
    "Territory",
    "Unit",
    "UnitTypes",
    "WelfareDiplomacyConfig",
    "WelfareDiplomacyEnvException",
    "WelfareDiplomacyGame",
    "build_map_from_spec",
    "calculate_adjustments",
    "resolve_adjustment",
    "resolve_retreats",
    "resolve_turn",
    "resolve_turn_with_details",
    "root_nash_welfare",
    "territory_is_convoy_compatible",
    "unit_can_enter",
    "unit_can_support",
    "unit_type_can_enter",
]
