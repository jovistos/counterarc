"""Domain-general structural ontology of a multi-seat episode.

A topology names the payoff structure, the factions that compete or cooperate
over utility, and the mapping from seats to factions.  It contains no
environment vocabulary: a two-faction team zero-sum game, an N-player
general-sum game, and a cooperative game are all described by this single
value object.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, field_validator

SeatId: TypeAlias = str
FactionId: TypeAlias = str
PayoffKind = Literal["zero_sum", "team_zero_sum", "general_sum", "cooperative"]


class GameTopology(BaseModel):
    """Immutable structural description of an episode's game."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    payoff_kind: PayoffKind
    factions: tuple[FactionId, ...]
    seat_factions: Mapping[SeatId, FactionId]
    utility_unit: str = "win_share"
    baseline_utility: float = 0.5
    raw_utility_bounds: tuple[float, float] = (0.0, 1.0)

    @field_validator("factions")
    @classmethod
    def _unique_factions(cls, value: tuple[FactionId, ...]) -> tuple[FactionId, ...]:
        clean = tuple(str(faction) for faction in value)
        if not clean:
            raise ValueError("topology requires at least one faction")
        if len(set(clean)) != len(clean):
            raise ValueError("topology factions must be unique")
        return clean

    @field_validator("raw_utility_bounds")
    @classmethod
    def _ordered_bounds(cls, value: tuple[float, float]) -> tuple[float, float]:
        low, high = float(value[0]), float(value[1])
        if low >= high:
            raise ValueError("raw_utility_bounds must be ordered and non-empty")
        return (low, high)

    def faction_of(self, seat_id: SeatId) -> FactionId:
        seat = str(seat_id)
        if seat not in self.seat_factions:
            raise KeyError(f"unknown seat {seat_id!r}")
        return str(self.seat_factions[seat])

    def seats_for_faction(self, faction_id: FactionId) -> tuple[SeatId, ...]:
        faction = str(faction_id)
        return tuple(
            str(seat)
            for seat, seat_faction in self.seat_factions.items()
            if str(seat_faction) == faction
        )

    def normalize_utility(self, raw_value: float) -> float:
        """Maps a raw utility into the normalized ``[0, 1]`` meta-game space."""
        low, high = self.raw_utility_bounds
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            return float(self.baseline_utility)
        if value != value:  # NaN
            return float(self.baseline_utility)
        span = high - low
        if span <= 0.0:
            return float(self.baseline_utility)
        normalized = (value - low) / span
        return max(0.0, min(1.0, normalized))


__all__ = ["FactionId", "GameTopology", "PayoffKind", "SeatId"]
