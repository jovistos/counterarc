# Copyright 2021 DeepMind Technologies Limited & 2023 Welfare Diplomacy Authors
# (mukobi/welfare-diplomacy & hannaherlebach/welfare_diplomacy_baselines, Apache-2.0)
#
# References:
#   - https://github.com/mukobi/welfare-diplomacy (commit 60520aaa4661e4c95abfd30ce6483990bb127567)
#   - https://github.com/hannaherlebach/welfare_diplomacy_baselines
#     (commit 6657a1ad485166dada1dba3cb09492869e69fb07)
#   - Mukobi et al. (2023), "Welfare Diplomacy: Benchmarking Language Model Cooperation."
#     NeurIPS 2023 Datasets and Benchmarks Track (arXiv:2310.08901).

"""Welfare Diplomacy game state machine, slate enumerator, and Nash welfare metrics."""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from .adjudicator import (
    AdjustmentCommand,
    AdjustmentCreateCommand,
    AdjustmentDisbandCommand,
    CoastTerritory,
    Command,
    HoldCommand,
    LandTerritory,
    Map,
    MoveCommand,
    OwnershipMap,
    Player,
    RetreatCommand,
    RetreatDisbandCommand,
    RetreatMoveCommand,
    SeaTerritory,
    SupportCommand,
    Unit,
    UnitTypes,
    WelfareDiplomacyEnvException,
    applicable_territories,
    calculate_adjustments,
    resolve_adjustment,
    resolve_retreats,
    resolve_turn_with_details,
    unit_can_enter,
    unit_can_support,
)
from .maps import (
    BICOASTAL_CODE_TO_COAST,
    COAST_TO_BICOASTAL_CODE,
    CODE_TO_PROVINCE,
    MAP_SPECS,
    PROVINCE_TO_CODE,
    build_map_from_spec,
)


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
        if territory_name in COAST_TO_BICOASTAL_CODE:
            terr = self.game_map.name_map[territory_name]
            assert isinstance(terr, CoastTerritory)
            if len(terr.parent.coasts) > 1:
                return COAST_TO_BICOASTAL_CODE[territory_name]
            return PROVINCE_TO_CODE[terr.parent.name]
        terr = self.game_map.name_map[territory_name]
        if isinstance(terr, CoastTerritory):
            return PROVINCE_TO_CODE[terr.parent.name]
        return PROVINCE_TO_CODE[territory_name]

    def code_to_territory(self, code: str, *, unit_type: UnitTypes) -> str:
        clean = str(code).strip().upper()
        if unit_type == UnitTypes.FLEET and clean in BICOASTAL_CODE_TO_COAST:
            coast_name = BICOASTAL_CODE_TO_COAST[clean]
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
        """Counts adjacent enemy units (used by ``SmartDisband``)."""
        base_terr = self.game_map.relevant_name_for_territory(unit.position)
        adj_provs: set[str] = set()
        for candidate in applicable_territories(self.game_map, base_terr):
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
                for adj_name in sorted(self.game_map.adjacency[unit.position]):
                    adj_terr = self.game_map.name_map[adj_name]
                    if unit_can_enter(self.game_map, unit, adj_terr):
                        orders.append(f"{u_str} - {self.territory_to_code(adj_name)}")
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

            slates_a.append(("WAIVE",))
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
        if len(destinations) != len(set(destinations)):
            return False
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
        """Returns base codes in ``target_codes`` reachable in 1 move from ``from_code``."""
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
        """Returns owned SC codes of ``power_name`` reachable in 1 move by any foreign unit."""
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
                score += 100.0
            for order in slate:
                toks = order.split()
                src = toks[1].split("/")[0] if len(toks) >= 2 else ""
                if len(toks) == 3 and toks[2] == "H":
                    if src in unowned_scs:
                        score += 6.5
                elif len(toks) == 4 and toks[2] == "-":
                    dst_raw = toks[3]
                    dst = dst_raw.split("/")[0]
                    if dst in unowned_scs:
                        score += 6.5
                    elif dst in enemy_scs:
                        score += 4.5
                    elif self.unit_can_reach_any_province(toks[0], dst_raw, unowned_scs):
                        score += 5.2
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
            conflicts = self._record_movement_interactions(commands)
            retreat_results, _resolutions = resolve_turn_with_details(self.game_map, commands)
            self.order_history[phase_name] = recorded_orders
            self.pending_orders = {p: [] for p in self.spec.powers}

            has_retreats = any(
                opts is not None
                for units in retreat_results.values()
                for opts in units.values()
            )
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
                            p_eff.append(
                                f"{self.format_unit(unit)} R {self.territory_to_code(dest)}"
                            )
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
    "DiplomacyMessage",
    "PhaseSnapshot",
    "WelfareDiplomacyConfig",
    "WelfareDiplomacyGame",
    "root_nash_welfare",
]
