# Copyright (c) 2017 Aric Parkinson (taparkins/pydip, MIT License)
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
# Upstream open-source implementation adapted here:
#   - DATC-Compliant Diplomacy Adjudicator:
#     Repository: https://github.com/taparkins/pydip
#     Commit:     6144170e619af44d20f4eec69a2a5730553d56e3
#     License:    MIT (Copyright 2017 Aric Parkinson)
#     Algorithm:  Lucas Kruijswijk, "The Math of Adjudication" (DipMath Chp. 6,
#                 http://www.diplom.org/Zine/S2009M/Kruijswijk/DipMath_Chp6.htm)
#
# Published game-rule extension implemented on top of PyDip:
#   - Voluntary Winter unit disbanding rule from Mukobi et al. (2023),
#     "Welfare Diplomacy: Benchmarking Language Model Cooperation",
#     NeurIPS 2023 Datasets and Benchmarks Track (arXiv:2310.08901).

"""Vendored, instance-isolated PyDip DATC Diplomacy adjudicator.

Encapsulates adjudication state in a per-call ``_AdjudicatorState`` so
concurrent matches never collide on module globals, and fixes the upstream
``other.desination`` typo in ``SupportCommand.__eq__`` and
``ConvoyTransportCommand.__eq__``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from functools import reduce
from typing import Any


class WelfareDiplomacyEnvException(RuntimeError):
    """Raised when an illegal Diplomacy or Welfare Diplomacy transition is attempted."""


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

    def get_convoy_transports(
        self, source_name: str, destination_name: str
    ) -> list[ConvoyTransportCommand]:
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


def applicable_territories(game_map: Map, territory_name: str) -> set[str]:
    """Returns a province name together with its parent and sibling coasts."""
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
            occupations |= applicable_territories(game_map, cmd.destination)
        else:
            occupations |= applicable_territories(game_map, cmd.unit.position)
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
                        t not in applicable_territories(game_map, att.unit.position)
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
    exactly. When ``welfare=True``, implements ``mukobi/welfare-diplomacy``
    ``WELFARE`` rule: a power may either build up to ``max(0, |centers| - |units|)``
    units on unoccupied owned home supply centers or voluntarily disband any
    number of its existing units (never both in the same phase).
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


__all__ = [
    "AdjustmentCommand",
    "AdjustmentCreateCommand",
    "AdjustmentDisbandCommand",
    "CoastTerritory",
    "Command",
    "CommandMap",
    "ConvoyMoveCommand",
    "ConvoyTransportCommand",
    "HoldCommand",
    "LandTerritory",
    "Map",
    "MoveCommand",
    "OwnershipMap",
    "Player",
    "ResolutionState",
    "RetreatCommand",
    "RetreatDisbandCommand",
    "RetreatMoveCommand",
    "SeaTerritory",
    "SupplyCenterMap",
    "SupportCommand",
    "Territory",
    "Unit",
    "UnitTypes",
    "WelfareDiplomacyEnvException",
    "applicable_territories",
    "calculate_adjustments",
    "resolve_adjustment",
    "resolve_retreats",
    "resolve_turn",
    "resolve_turn_with_details",
    "territory_is_convoy_compatible",
    "unit_can_enter",
    "unit_can_support",
    "unit_type_can_enter",
]
