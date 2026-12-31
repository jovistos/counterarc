"""Domain-neutral common-knowledge symmetry coordination.

Simultaneous decisions by symmetric teammates can collide unless they share a
deterministic symmetry breaker.  ``SymmetryCoordinator`` reads active
``scope="group"`` common-knowledge memberships from the seat's timeline,
intersects them with the public eligible actors, ranks that coalition by public
seat order, and rotates the ranking with a hash of the public history plus
turn ``(step, stage_id)``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from canonarc import RetrievalQuery
from canonarc.epistemics import POVSpec
from pydantic import BaseModel, ConfigDict

from counterarc.core.epistemic_ir import (
    PartitionCoordinationSpec,
    QuotaCoordinationSpec,
)

CoordinationSpec = QuotaCoordinationSpec | PartitionCoordinationSpec


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CoordinationPlan(BaseModel):
    """Deterministic rotated ranking for one common-knowledge group."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    group_members: tuple[str, ...]
    ranked_members: tuple[str, ...]
    rotation_index: int
    public_history_hash: str

    def rank_of(self, member_id: str) -> int:
        member = str(member_id)
        for index, ranked in enumerate(self.ranked_members):
            if ranked == member:
                return index
        raise KeyError(f"{member_id!r} is not in this coordination group")

    def rotated_members(self) -> tuple[str, ...]:
        if not self.ranked_members:
            return ()
        rotation = int(self.rotation_index) % len(self.ranked_members)
        return self.ranked_members[rotation:] + self.ranked_members[:rotation]


class SymmetryCoordinator:
    """Ranks eligible actors and resolves typed quota/partition directives."""

    def __init__(
        self,
        self_id: str,
        *,
        timeline: Any | None = None,
        seat_order: Mapping[str, int] | Sequence[str] | None = None,
    ) -> None:
        self.self_id = str(self_id)
        self.timeline = timeline
        if isinstance(seat_order, Mapping):
            self._seat_order: dict[str, int] = {
                str(member): int(rank) for member, rank in seat_order.items()
            }
        elif seat_order is not None:
            self._seat_order = {
                str(member): index for index, member in enumerate(seat_order)
            }
        else:
            self._seat_order = {}

    @property
    def seat_ids(self) -> tuple[str, ...]:
        return tuple(self._seat_order)

    def public_history_token(
        self,
        *,
        step: int | None = None,
        stage_id: str | None = None,
    ) -> str:
        """Hashes public non-speech episodes plus optional ``(step, stage_id)``."""
        prefix_parts: list[str] = []
        if step is not None:
            prefix_parts.append(f"step={int(step)}")
        if stage_id is not None and str(stage_id):
            prefix_parts.append(f"stage={stage_id}")
        if self.timeline is None:
            return _stable_hash("|".join(prefix_parts)) if prefix_parts else ""
        context = self.timeline.retrieve_context(
            int(self.timeline.info().head_step) + 1,
            RetrievalQuery(
                pov=POVSpec.public(),
                top_k_episodes=1024,
                top_k_voice=0,
                fallback_on_empty_mentions="all",
                skip_semantic_scoring=True,
                inclusive=True,
            ),
        )
        episode_ids = sorted(
            episode_id
            for episode in context.episodes
            if (episode_id := str(episode.episode_id))
            and not episode_id.startswith("ep_speech_")
        )
        parts = [*prefix_parts, *episode_ids]
        return _stable_hash("|".join(parts))

    def _rank_key(self, member_id: str) -> tuple[int, str]:
        rank = self._seat_order.get(member_id)
        if rank is None:
            return (1_000_000, member_id)
        return (rank, member_id)

    @staticmethod
    def _members_from_belief(payload: Any) -> frozenset[str]:
        """Reads structured group-membership metadata from a group-scoped belief payload."""
        members: set[str] = set()
        if isinstance(payload, Mapping):
            raw = (
                payload.get("group_members")
                or payload.get("members")
                or payload.get("group")
            )
            if isinstance(raw, str):
                raw = [raw]
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                members.update(str(member) for member in raw if str(member))
        return frozenset(members)

    def active_groups(self) -> tuple[frozenset[str], ...]:
        """Returns active group-scope common-knowledge memberships containing self."""
        if self.timeline is None:
            return ()
        step = int(self.timeline.info().head_step)
        resolved = self.timeline.epistemics.resolve_pov([self.self_id], at_step=step)
        groups: set[frozenset[str]] = set()
        for belief in resolved:
            if str(belief.scope) != "group":
                continue
            members = self._members_from_belief(belief.believed_value)
            if not members and str(belief.target_type) == "entity":
                members = frozenset({self.self_id, str(belief.target_key)})
            if self.self_id in members and len(members) > 1:
                groups.add(members)
        return tuple(
            sorted(groups, key=lambda group: (-len(group), tuple(sorted(group))))
        )

    def coordination_group(
        self,
        eligible_actors: Sequence[str],
        *,
        active_groups: Sequence[frozenset[str]] | None = None,
    ) -> tuple[str, ...] | None:
        """Intersects public eligible actors with one active common-knowledge group."""
        eligible = tuple(str(actor) for actor in eligible_actors)
        if self.self_id not in eligible or len(eligible) < 2:
            return None
        groups = (
            self.active_groups() if active_groups is None else tuple(active_groups)
        )
        candidates: list[tuple[str, ...]] = []
        for group in groups:
            overlap = tuple(actor for actor in eligible if actor in group)
            if self.self_id in overlap and len(overlap) >= 2:
                candidates.append(overlap)
        if not candidates:
            return None
        return max(candidates, key=lambda group: (len(group), tuple(sorted(group))))

    def plan(
        self,
        *,
        group_members: Sequence[str] | None = None,
        history_token: str | None = None,
    ) -> CoordinationPlan:
        if group_members is None:
            members = tuple(self._seat_order) or (self.self_id,)
        else:
            members = tuple(str(member) for member in group_members)
        if self.self_id not in members:
            members = (self.self_id, *members)
        members = tuple(dict.fromkeys(members))
        ranked = tuple(sorted(members, key=self._rank_key))
        token = (
            self.public_history_token() if history_token is None else str(history_token)
        )
        digest = _stable_hash(f"{token}|{','.join(sorted(members))}")
        rotation = int(digest[:16], 16) % len(ranked) if ranked else 0
        return CoordinationPlan(
            group_members=members,
            ranked_members=ranked,
            rotation_index=rotation,
            public_history_hash=digest,
        )

    def resolve_with_plan(
        self,
        spec: QuotaCoordinationSpec | PartitionCoordinationSpec,
        *,
        legal_action_ids: Collection[str],
        history_token: str | None = None,
        active_groups: Sequence[frozenset[str]] | None = None,
    ) -> tuple[str | None, CoordinationPlan | None]:
        """Resolves ``(assigned_action, plan)`` in one pass without redundant POV queries."""
        legal = {str(action_id) for action_id in legal_action_ids}
        eligible = (
            tuple(str(actor) for actor in spec.eligible_actors)
            if spec.eligible_actors
            else tuple(self._seat_order) or (self.self_id,)
        )
        group = self.coordination_group(eligible, active_groups=active_groups)
        if group is None:
            return None, None
        plan = self.plan(group_members=group, history_token=history_token)
        order = plan.rotated_members()
        if isinstance(spec, QuotaCoordinationSpec):
            active_count = max(0, min(int(spec.active_count), len(order)))
            assigned = (
                spec.active_action
                if self.self_id in set(order[:active_count])
                else spec.passive_action
            )
        else:
            ordered_actions = tuple(str(action) for action in spec.ordered_actions)
            if not ordered_actions:
                return None, plan
            index = order.index(self.self_id) if self.self_id in order else 0
            assigned = ordered_actions[index % len(ordered_actions)]
        return (assigned if assigned and assigned in legal else None), plan

    def resolve_action(
        self,
        spec: QuotaCoordinationSpec | PartitionCoordinationSpec,
        *,
        legal_action_ids: Collection[str],
        history_token: str | None = None,
        active_groups: Sequence[frozenset[str]] | None = None,
    ) -> str | None:
        """Returns this seat's coordinated action id, or ``None`` if inapplicable."""
        assigned, _plan = self.resolve_with_plan(
            spec,
            legal_action_ids=legal_action_ids,
            history_token=history_token,
            active_groups=active_groups,
        )
        return assigned


__all__ = ["CoordinationPlan", "SymmetryCoordinator"]
