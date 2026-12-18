"""Common-knowledge coordination over active group-scope memberships.

Simultaneous decisions by symmetric teammates collide unless they share a
deterministic symmetry breaker. The coordinator reads active ``scope="group"``
knowledge from the agent's timeline, hashes the public history, and ranks group
members by a public seat order to assign asymmetric roles.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from canonarc.engine.config import RetrievalQuery
from canonarc.epistemics import POVSpec


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CoordinationPlan:
    """Deterministic round roles for one common-knowledge group."""

    group_members: tuple[str, ...]
    ranked_members: tuple[str, ...]
    floater_ids: tuple[str, ...]
    disruptor_id: str
    primary_actor_id: str
    public_history_hash: str
    rotation_index: int

    def role_for(self, member_id: str) -> str:
        if member_id == self.disruptor_id:
            return "active_disruptor"
        if member_id == self.primary_actor_id:
            return "designated_primary_actor"
        if member_id in self.floater_ids:
            return "deep_cover_floater"
        raise KeyError(f"{member_id!r} is not in this coordination group")

    def roles(self) -> dict[str, str]:
        return {member: self.role_for(member) for member in self.group_members}


class CommonKnowledgeCoordinator:
    """Reads group-scope facts and breaks simultaneous symmetry publicly."""

    def __init__(
        self,
        timeline: Any,
        self_id: str,
        *,
        seat_order: Mapping[str, int] | Sequence[str] | None = None,
    ) -> None:
        self.timeline = timeline
        self.self_id = str(self_id)
        if isinstance(seat_order, Mapping):
            self._seat_order: dict[str, int] = {
                str(member): int(rank) for member, rank in seat_order.items()
            }
        elif seat_order is not None:
            self._seat_order = {
                str(member): rank for rank, member in enumerate(seat_order)
            }
        else:
            self._seat_order = {}

    # -- Public history -------------------------------------------------
    def _head_step(self) -> int:
        return int(self.timeline.info().head_step)

    def public_history_token(self) -> str:
        """Hash of the canonical public episode-id stream visible through ``POVSpec.public``."""
        step = self._head_step() + 1
        context = self.timeline.retrieve_context(
            step,
            RetrievalQuery(
                pov=POVSpec.public(),
                top_k_episodes=1024,
                top_k_voice=0,
                fallback_on_empty_mentions="all",
                skip_semantic_scoring=True,
                inclusive=True,
            ),
        )
        # Exclude speaker-local StepRunner draft episodes (`ep_speech_*`) so every
        # seat hashes the exact same environment-broadcast public event IDs.
        episode_ids = sorted(
            episode_id
            for episode in context.episodes
            if (episode_id := str(getattr(episode, "episode_id", "")))
            and not episode_id.startswith("ep_speech_")
        )
        return _stable_hash("|".join(episode_ids))

    # -- Group membership ----------------------------------------------
    @staticmethod
    def _members_from_belief(
        target_key: str, payload: Any
    ) -> frozenset[str]:
        members: set[str] = set()
        if isinstance(payload, Mapping):
            raw = payload.get("group_members") or payload.get("members") or payload.get("group")
            if isinstance(raw, str):
                raw = [raw]
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                members.update(str(member) for member in raw if str(member))
        if not members and target_key.startswith("group:"):
            body = target_key.split(":", 1)[1]
            for separator in ("|", ","):
                if separator in body:
                    members.update(part.strip() for part in body.split(separator) if part.strip())
                    break
            else:
                if body.strip():
                    members.add(body.strip())
        return frozenset(members)

    def active_groups(self) -> tuple[frozenset[str], ...]:
        """Returns active group-scope common-knowledge memberships containing self."""
        step = self._head_step()
        resolved = self.timeline.epistemics.resolve_pov([self.self_id], at_step=step)
        groups: set[frozenset[str]] = set()
        for belief in resolved:
            if str(getattr(belief, "scope", "")) != "group":
                continue
            members = self._members_from_belief(
                str(getattr(belief, "target_key", "")),
                getattr(belief, "believed_value", None),
            )
            if not members and getattr(belief, "target_type", "") == "entity":
                members = frozenset({self.self_id, str(belief.target_key)})
            if self.self_id in members and len(members) > 1:
                groups.add(members)
        return tuple(
            sorted(groups, key=lambda group: (-len(group), tuple(sorted(group))))
        )

    def faction_members(self) -> frozenset[str]:
        """Returns the largest active group containing self, or ``{self}``."""
        groups = self.active_groups()
        if groups:
            return groups[0]
        return frozenset({self.self_id})

    def _group_seat_rank(self, member_id: str) -> tuple[int, str]:
        rank = self._seat_order.get(member_id)
        if rank is None:
            # Public lexical order is the fallback when no explicit seat order
            # was supplied. It is still identical for every group member.
            return (1_000_000, member_id)
        return (rank, member_id)

    # -- Role assignment ------------------------------------------------
    def plan(
        self,
        *,
        group_members: Sequence[str] | None = None,
        history_token: str | None = None,
    ) -> CoordinationPlan:
        members = (
            tuple(str(member) for member in group_members)
            if group_members is not None
            else tuple(self.faction_members())
        )
        if not members:
            members = (self.self_id,)
        if self.self_id not in members:
            members = (self.self_id, *members)
        members = tuple(dict.fromkeys(members))
        ranked = tuple(sorted(members, key=self._group_seat_rank))
        token = self.public_history_token() if history_token is None else str(history_token)
        digest = _stable_hash(f"{token}|{','.join(sorted(members))}")
        rotation = int(digest[:16], 16) % len(ranked)
        disruptor = ranked[rotation]
        if len(ranked) > 1:
            primary = ranked[(rotation + 1) % len(ranked)]
        else:
            primary = ranked[0]
        floaters = tuple(member for member in ranked if member != disruptor)
        return CoordinationPlan(
            group_members=members,
            ranked_members=ranked,
            floater_ids=floaters,
            disruptor_id=disruptor,
            primary_actor_id=primary,
            public_history_hash=digest,
            rotation_index=rotation,
        )

    def sabotage_assignments(
        self,
        *,
        required_failures: int,
        group_members: Sequence[str] | None = None,
        on_team: Sequence[str] | None = None,
        history_token: str | None = None,
        fail_action: str = "fail",
        pass_action: str = "pass",
    ) -> dict[str, str]:
        """Assigns group members' action labels so one-fail tasks are never doubled."""
        plan = self.plan(group_members=group_members, history_token=history_token)
        members_on_team = list(plan.group_members) if on_team is None else [
            str(member) for member in on_team if str(member) in plan.group_members
        ]
        members_on_team = list(dict.fromkeys(members_on_team))
        ordered = [
            plan.disruptor_id,
            plan.primary_actor_id,
            *[member for member in plan.ranked_members if member not in {
                plan.disruptor_id,
                plan.primary_actor_id,
            }],
        ]
        ordered_on_team = [member for member in ordered if member in members_on_team]
        sabotage_count = max(0, min(int(required_failures), len(ordered_on_team)))
        saboteurs = set(ordered_on_team[:sabotage_count])
        assignments = {
            member: (fail_action if member in saboteurs else pass_action)
            for member in members_on_team
        }
        if on_team is None:
            assignments.update(
                {member: pass_action for member in plan.group_members if member not in assignments}
            )
        return assignments

    def role_for_member(
        self,
        member_id: str,
        *,
        group_members: Sequence[str] | None = None,
        history_token: str | None = None,
    ) -> str:
        return self.plan(group_members=group_members, history_token=history_token).role_for(member_id)


class PublicHistoryCoordinator(CommonKnowledgeCoordinator):
    """Backward-friendly alias emphasizing the public-history hash."""


def common_knowledge_roles(
    timeline: Any,
    *,
    self_id: str,
    seat_order: Mapping[str, int] | Sequence[str] | None = None,
    history_token: str | None = None,
) -> CoordinationPlan:
    """Convenience helper returning the current group plan."""
    return CommonKnowledgeCoordinator(timeline, self_id, seat_order=seat_order).plan(
        history_token=history_token
    )



__all__ = [
    "CommonKnowledgeCoordinator",
    "CoordinationPlan",
    "PublicHistoryCoordinator",
    "common_knowledge_roles",
]
