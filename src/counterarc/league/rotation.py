"""Topology-aware seat/faction rotation designs.

A rotation assigns candidate and opponent ownership to seats while preserving
the faction layout:

* Two-faction games swap which faction the candidate controls.
* N-faction games (N > 2) run one rotation per focal faction with the candidate
  on that faction and the opponent on all others.
* Single-faction cooperative games (N >= 2 seats) rotate one focal candidate
  seat across N-1 opponent teammates via :class:`CooperativeSeatRotationDesign`
  (falling back to homogeneous self-play only when N == 1 or both policies are
  identical).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from counterarc.core.topology import GameTopology

Owner = Literal["candidate", "opponent"]
RotationMode = Literal["auto", "coalition_defense", "selfplay"]


class SeatRoleAssignment(BaseModel):
    """One seat's ownership inside a rotation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seat_id: str
    faction_id: str
    owner: Owner
    policy_id: str


@runtime_checkable
class RotationDesign(Protocol):
    """Produces the complete set of rotations for one topology."""

    def rotations(
        self,
        topology: GameTopology,
        *,
        candidate_policy_id: str,
        opponent_policy_id: str,
    ) -> tuple[tuple[SeatRoleAssignment, ...], ...]: ...


def _rotation_for_faction(
    topology: GameTopology,
    candidate_faction: str,
    *,
    candidate_policy_id: str,
    opponent_policy_id: str,
) -> tuple[SeatRoleAssignment, ...]:
    assignments: list[SeatRoleAssignment] = []
    for seat_id in topology.seat_factions:
        faction_id = topology.faction_of(seat_id)
        owner: Owner = "candidate" if faction_id == candidate_faction else "opponent"
        assignments.append(
            SeatRoleAssignment(
                seat_id=str(seat_id),
                faction_id=faction_id,
                owner=owner,
                policy_id=(
                    candidate_policy_id if owner == "candidate" else opponent_policy_id
                ),
            )
        )
    return tuple(assignments)


class FactionSwapDesign:
    """Two-faction rotation: candidate controls each faction in turn."""

    def rotations(
        self,
        topology: GameTopology,
        *,
        candidate_policy_id: str,
        opponent_policy_id: str,
    ) -> tuple[tuple[SeatRoleAssignment, ...], ...]:
        if len(topology.factions) != 2:
            raise ValueError(
                "FactionSwapDesign requires exactly two factions, "
                f"got {len(topology.factions)}"
            )
        return tuple(
            _rotation_for_faction(
                topology,
                faction,
                candidate_policy_id=candidate_policy_id,
                opponent_policy_id=opponent_policy_id,
            )
            for faction in topology.factions
        )


class FocalFactionRotationDesign:
    """N-faction rotation: candidate is focal on each faction in turn."""

    def rotations(
        self,
        topology: GameTopology,
        *,
        candidate_policy_id: str,
        opponent_policy_id: str,
    ) -> tuple[tuple[SeatRoleAssignment, ...], ...]:
        if len(topology.factions) < 2:
            raise ValueError("FocalFactionRotationDesign requires at least two factions")
        return tuple(
            _rotation_for_faction(
                topology,
                faction,
                candidate_policy_id=candidate_policy_id,
                opponent_policy_id=opponent_policy_id,
            )
            for faction in topology.factions
        )


class CooperativeSeatRotationDesign:
    """1-faction cooperative rotation: 1 focal candidate seat vs N-1 opponent teammates.

    Falls back to :class:`HomogeneousSelfPlayDesign` only when there is a single
    seat (``N == 1``) or when ``candidate_policy_id == opponent_policy_id``.
    """

    def rotations(
        self,
        topology: GameTopology,
        *,
        candidate_policy_id: str,
        opponent_policy_id: str,
    ) -> tuple[tuple[SeatRoleAssignment, ...], ...]:
        seats = tuple(str(seat_id) for seat_id in topology.seat_factions)
        if len(seats) <= 1 or str(candidate_policy_id) == str(opponent_policy_id):
            return HomogeneousSelfPlayDesign().rotations(
                topology,
                candidate_policy_id=candidate_policy_id,
                opponent_policy_id=opponent_policy_id,
            )
        rotations: list[tuple[SeatRoleAssignment, ...]] = []
        for focal_seat in seats:
            assignments: list[SeatRoleAssignment] = []
            for seat_id in seats:
                owner: Owner = "candidate" if seat_id == focal_seat else "opponent"
                assignments.append(
                    SeatRoleAssignment(
                        seat_id=seat_id,
                        faction_id=topology.faction_of(seat_id),
                        owner=owner,
                        policy_id=(
                            str(candidate_policy_id)
                            if owner == "candidate"
                            else str(opponent_policy_id)
                        ),
                    )
                )
            rotations.append(tuple(assignments))
        return tuple(rotations)


class ProfileTableDesign:
    """Evaluates explicit N-policy profiles, one rotation row per profile."""

    def __init__(
        self, profiles: Mapping[str, str] | Sequence[Mapping[str, str]]
    ) -> None:
        if isinstance(profiles, Mapping):
            rows: tuple[Mapping[str, str], ...] = (dict(profiles),)
        else:
            rows = tuple(dict(profile) for profile in profiles)
        if not rows:
            raise ValueError("ProfileTableDesign requires at least one profile")
        if any(not row for row in rows):
            raise ValueError("ProfileTableDesign profiles must not be empty")
        self._profiles = tuple(
            {str(key): str(value) for key, value in row.items()} for row in rows
        )

    @property
    def profiles(self) -> tuple[Mapping[str, str], ...]:
        return tuple(dict(profile) for profile in self._profiles)

    def rotations(
        self,
        topology: GameTopology,
        *,
        candidate_policy_id: str,
        opponent_policy_id: str,
    ) -> tuple[tuple[SeatRoleAssignment, ...], ...]:
        del opponent_policy_id
        rotations: list[tuple[SeatRoleAssignment, ...]] = []
        for profile in self._profiles:
            assignments: list[SeatRoleAssignment] = []
            for seat_id, faction_id in topology.seat_factions.items():
                seat = str(seat_id)
                faction = str(faction_id)
                policy_id = profile.get(seat, profile.get(faction))
                if policy_id is None:
                    raise ValueError(
                        f"profile does not assign policy for seat {seat!r} "
                        f"(faction {faction!r})"
                    )
                owner: Owner = (
                    "candidate"
                    if str(policy_id) == str(candidate_policy_id)
                    else "opponent"
                )
                assignments.append(
                    SeatRoleAssignment(
                        seat_id=seat,
                        faction_id=faction,
                        owner=owner,
                        policy_id=str(policy_id),
                    )
                )
            if not any(assignment.owner == "candidate" for assignment in assignments):
                raise ValueError(
                    "ProfileTableDesign profile has no seat assigned to "
                    f"candidate policy {candidate_policy_id!r}"
                )
            rotations.append(tuple(assignments))
        return tuple(rotations)


def auto_rotation_design(topology: GameTopology) -> RotationDesign:
    """Selects FactionSwap (2 factions), FocalFactionRotation (>2), or CooperativeSeatRotation (1)."""
    if len(topology.factions) == 2:
        return FactionSwapDesign()
    if len(topology.factions) > 2:
        return FocalFactionRotationDesign()
    return CooperativeSeatRotationDesign()


class CoalitionDefenseRotationDesign:
    """(N-1)-vs-1 coalition defense: opponent infiltrates each faction in turn."""

    def rotations(
        self,
        topology: GameTopology,
        *,
        candidate_policy_id: str,
        opponent_policy_id: str,
    ) -> tuple[tuple[SeatRoleAssignment, ...], ...]:
        if len(topology.factions) < 2:
            raise ValueError(
                "CoalitionDefenseRotationDesign requires at least two factions"
            )
        rotations: list[tuple[SeatRoleAssignment, ...]] = []
        for infiltrator_faction in topology.factions:
            assignments: list[SeatRoleAssignment] = []
            for seat_id in topology.seat_factions:
                faction_id = topology.faction_of(seat_id)
                owner: Owner = (
                    "opponent" if faction_id == infiltrator_faction else "candidate"
                )
                assignments.append(
                    SeatRoleAssignment(
                        seat_id=str(seat_id),
                        faction_id=faction_id,
                        owner=owner,
                        policy_id=(
                            candidate_policy_id
                            if owner == "candidate"
                            else opponent_policy_id
                        ),
                    )
                )
            rotations.append(tuple(assignments))
        return tuple(rotations)


class HomogeneousSelfPlayDesign:
    """Single non-rotated match per deal where all seats run the candidate policy."""

    def rotations(
        self,
        topology: GameTopology,
        *,
        candidate_policy_id: str,
        opponent_policy_id: str,
    ) -> tuple[tuple[SeatRoleAssignment, ...], ...]:
        del opponent_policy_id
        assignments = tuple(
            SeatRoleAssignment(
                seat_id=str(seat_id),
                faction_id=topology.faction_of(seat_id),
                owner="candidate",
                policy_id=str(candidate_policy_id),
            )
            for seat_id in topology.seat_factions
        )
        return (assignments,)


def resolve_rotation_design(
    topology: GameTopology,
    mode: RotationMode = "auto",
) -> RotationDesign:
    """Resolves a declarative rotation mode against ``topology``."""
    clean = str(mode).strip().lower()
    if clean == "auto":
        return auto_rotation_design(topology)
    if clean == "coalition_defense":
        return CoalitionDefenseRotationDesign()
    if clean == "selfplay":
        return HomogeneousSelfPlayDesign()
    raise ValueError(
        f"unknown rotation mode {mode!r}; expected auto, coalition_defense, or selfplay"
    )


class ModeRotationDesign(BaseModel):
    """Topology-deferred RotationDesign wrapper for declarative CLI modes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: RotationMode = "auto"

    def rotations(
        self,
        topology: GameTopology,
        *,
        candidate_policy_id: str,
        opponent_policy_id: str,
    ) -> tuple[tuple[SeatRoleAssignment, ...], ...]:
        return resolve_rotation_design(topology, self.mode).rotations(
            topology,
            candidate_policy_id=candidate_policy_id,
            opponent_policy_id=opponent_policy_id,
        )


def candidate_faction(rotation: Sequence[SeatRoleAssignment]) -> str:
    for assignment in rotation:
        if assignment.owner == "candidate":
            return assignment.faction_id
    return ""


def candidate_seats(rotation: Sequence[SeatRoleAssignment]) -> tuple[str, ...]:
    return tuple(
        assignment.seat_id for assignment in rotation if assignment.owner == "candidate"
    )


def opponent_seats(rotation: Sequence[SeatRoleAssignment]) -> tuple[str, ...]:
    return tuple(
        assignment.seat_id for assignment in rotation if assignment.owner == "opponent"
    )


__all__ = [
    "CoalitionDefenseRotationDesign",
    "CooperativeSeatRotationDesign",
    "FactionSwapDesign",
    "FocalFactionRotationDesign",
    "HomogeneousSelfPlayDesign",
    "ModeRotationDesign",
    "Owner",
    "ProfileTableDesign",
    "RotationDesign",
    "RotationMode",
    "SeatRoleAssignment",
    "auto_rotation_design",
    "candidate_faction",
    "candidate_seats",
    "opponent_seats",
    "resolve_rotation_design",
]
