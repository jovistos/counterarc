"""Avalon ``MultiAgentEnvPlugin`` implementation.

The plugin maps the vendored rules state machine onto universal sequential and
simultaneous stages.  It owns only rules-facing state: role visibility events,
public transcripts, anonymous task constraints, and strictly seat-scoped match
statistics.  Per-seat private worlds stay in the agents.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.core.match import event_visible_to
from counterarc.core.types import (
    ActionCandidate,
    ObservationEvent,
    SeatMatchMetrics,
    StageSpec,
    TurnDecision,
)

from .engine import AvalonGameEnvironment
from .presets import generate_presets
from .sanitizer import FACT_PREDICATES, AvalonDraftSanitizer

ROLE_ORDER: tuple[str, ...] = (
    "Merlin",
    "Percival",
    "Morgana",
    "Mordred",
    "Oberon",
    "Servant",
    "Minion",
    "Assassin",
)
EVIL_LABELS: frozenset[str] = frozenset(
    {"Assassin", "Morgana", "Mordred", "Oberon", "Minion"}
)
GOOD_LABELS: frozenset[str] = frozenset({"Merlin", "Percival", "Servant"})

_PHASE_DISCUSSION = "discussion"
_PHASE_PROPOSAL = "team_proposal"
_PHASE_TEAM_VOTE = "team_vote"
_PHASE_QUEST_VOTE = "quest_vote"
_PHASE_ASSASSINATION = "assassination"


class AvalonEnvPlugin:
    """Episode driver wrapping :class:`AvalonGameEnvironment`."""

    name = "avalon"
    fact_predicates = FACT_PREDICATES

    def __init__(
        self,
        preset: Mapping[str, Any] | None = None,
        *,
        seed: int = 0,
        num_players: int | None = None,
        variant: str | None = None,
    ) -> None:
        self.seed = int(seed)
        self._preset: dict[str, Any] = (
            {
                "num_players": int(preset["num_players"]),
                "quest_leader": int(preset["quest_leader"]),
                "role_names": [str(role) for role in preset["role_names"]],
            }
            if preset is not None
            else generate_presets(
                1,
                scenario="self_play",
                seed=self.seed,
                num_players=num_players or 5,
                variant=variant,
            )[0]
        )
        self.num_players = int(self._preset["num_players"])
        self.seat_ids: tuple[str, ...] = tuple(
            f"seat_{index}" for index in range(self.num_players)
        )
        self.env: AvalonGameEnvironment = AvalonGameEnvironment.from_presets(
            self._preset, seed=self.seed
        )
        self._stage: StageSpec | None = None
        self._next_step = 1
        self._discussion_queue: list[str] = []
        self._discussion_done_token: tuple[int, int] | None = None
        self._night_events: tuple[ObservationEvent, ...] = ()
        self._constraints: list[SubsetCountConstraint] = []
        self._metrics: dict[str, dict[str, Any]] = {}
        self.belief_queries: list[dict[str, Any]] = []
        self._reset_episode_state()
        self._seed_visibility()
        self._seed_belief_spaces()

    # -- Construction helpers -------------------------------------------
    @classmethod
    def from_preset(
        cls, preset: Mapping[str, Any], *, seed: int = 0
    ) -> AvalonEnvPlugin:
        return cls(preset, seed=seed)

    @classmethod
    def from_num_players(
        cls,
        num_players: int = 5,
        *,
        seed: int = 0,
        variant: str | None = None,
    ) -> AvalonEnvPlugin:
        return cls(num_players=num_players, seed=seed, variant=variant)

    @property
    def game(self) -> AvalonGameEnvironment:
        return self.env

    @property
    def environment(self) -> AvalonGameEnvironment:
        return self.env

    # -- Protocol basics ------------------------------------------------
    def participants(self) -> tuple[str, ...]:
        return self.seat_ids

    @property
    def seat_count(self) -> int:
        return self.num_players

    def seat_index(self, seat_id: str) -> int:
        return self.seat_ids.index(str(seat_id))

    def seat_factions(self) -> dict[str, str]:
        return {
            seat: ("good" if bool(self.env.is_good[index]) else "evil")
            for index, seat in enumerate(self.seat_ids)
        }

    def seat_roles(self) -> dict[str, str]:
        return {
            seat: str(self.env.role_names[index])
            for index, seat in enumerate(self.seat_ids)
        }

    def winner_side(self) -> str | None:
        if not self.env.done:
            return None
        return "good" if bool(self.env.good_victory) else "evil"

    def is_terminal(self) -> bool:
        return bool(self.env.done)

    def reset(self, *, seed: int | None = None) -> None:
        effective_seed = self.seed if seed is None else int(seed)
        self.env = AvalonGameEnvironment.from_presets(self._preset, seed=effective_seed)
        self._stage = None
        self._next_step = 1
        self._discussion_queue = []
        self._discussion_done_token = None
        self._constraints = []
        self._reset_episode_state()
        self._seed_visibility()
        self._seed_belief_spaces()

    def _reset_episode_state(self) -> None:
        self.belief_queries = []
        self._metrics = {
            seat: {
                "role_label": str(self.env.role_names[index]),
                "side": "good" if bool(self.env.is_good[index]) else "evil",
                "counters": Counter(),
                "sums": {},
                "brier_count": 0,
                "brier_sum": 0.0,
            }
            for index, seat in enumerate(self.seat_ids)
        }

    # -- Night visibility and exact role spaces -------------------------
    def _seed_visibility(self) -> None:
        events: list[ObservationEvent] = []
        roles = {
            seat: str(self.env.role_names[index])
            for index, seat in enumerate(self.seat_ids)
        }
        sides = self.seat_factions()
        all_role_terms = sorted(set(roles.values()))
        for seat in self.seat_ids:
            events.append(
                ObservationEvent(
                    event_id=f"seed_role_{seat}",
                    step=0,
                    kind="role_assignment",
                    actor_id=None,
                    summary=(
                        f"Your hidden role is {roles[seat]}; your side is {sides[seat]}."
                    ),
                    scope="chain",
                    chain=(seat,),
                    payload={
                        "seat": seat,
                        "role": roles[seat],
                        "side": sides[seat],
                        "secret_terms": all_role_terms,
                    },
                )
            )

        informed_evil = [
            seat
            for seat in self.seat_ids
            if sides[seat] == "evil" and roles[seat] != "Oberon"
        ]
        if len(informed_evil) > 1:
            group = tuple(informed_evil)
            visible_payload = {
                "visible_evil": list(group),
                "secret_terms": ["hidden teammate", "evil team"],
            }
            events.append(
                ObservationEvent(
                    event_id="seed_evil_group",
                    step=0,
                    kind="evil_team_visibility",
                    summary=(
                        "You can identify the other informed evil seats: "
                        + ", ".join(group)
                        + "."
                    ),
                    scope="group",
                    group_members=group,
                    payload=visible_payload,
                )
            )

        for seat in self.seat_ids:
            role = roles[seat]
            if role == "Merlin":
                visible = [
                    other
                    for other in self.seat_ids
                    if sides[other] == "evil"
                    and roles[other] in {"Assassin", "Morgana", "Oberon", "Minion"}
                ]
                events.append(
                    ObservationEvent(
                        event_id=f"seed_{seat}_merlin_vision",
                        step=0,
                        kind="special_vision",
                        summary=(
                            "Your special vision identifies these non-hidden evil seats: "
                            + (", ".join(visible) if visible else "none")
                            + "."
                        ),
                        scope="chain",
                        chain=(seat,),
                        payload={
                            "kind": "visible_evil",
                            "visible_evil": visible,
                            "hidden_role": "Mordred",
                            "secret_terms": ["Mordred", "Merlin"],
                        },
                    )
                )
            elif role == "Percival":
                ambiguous = [
                    other
                    for other in self.seat_ids
                    if roles[other] in {"Merlin", "Morgana"}
                ]
                events.append(
                    ObservationEvent(
                        event_id=f"seed_{seat}_ambiguous_vision",
                        step=0,
                        kind="special_vision",
                        summary=(
                            "You see two candidates for the same special pair, without "
                            "knowing which is which: "
                            + ", ".join(ambiguous)
                            + "."
                        ),
                        scope="chain",
                        chain=(seat,),
                        payload={
                            "kind": "two_role_ambiguity",
                            "candidates": ambiguous,
                            "label_pair": ["Merlin", "Morgana"],
                            "secret_terms": ["Merlin", "Morgana"],
                        },
                    )
                )
        self._night_events = tuple(events)

    def initial_observations(
        self, seat_id: str | None = None
    ) -> tuple[ObservationEvent, ...]:
        if seat_id is None:
            return self._night_events
        return tuple(
            event for event in self._night_events if event_visible_to(event, str(seat_id))
        )

    # Aliases used by some callers that describe the phase as night.
    night_observations = initial_observations
    initial_events = initial_observations

    def _labels_and_counts(self) -> tuple[tuple[str, ...], dict[str, int]]:
        counts = Counter(str(role) for role in self.env.role_names)
        labels = tuple(role for role in ROLE_ORDER if int(counts.get(role, 0)) > 0)
        if not labels:
            labels = tuple(sorted(counts))
        return labels, {label: int(counts.get(label, 0)) for label in labels}

    def _focal_pins(self, seat: str) -> dict[str, tuple[str, ...]]:
        index = self.seat_index(seat)
        labels, _counts = self._labels_and_counts()
        role = str(self.env.role_names[index])
        other_good = tuple(label for label in labels if label in GOOD_LABELS)
        other_evil = tuple(label for label in labels if label in EVIL_LABELS)
        pins: dict[str, tuple[str, ...]] = {seat: (role,)}
        side_by_index = [int(side) for side in self.env.get_partial_sides(index)]
        for other_index, side in enumerate(side_by_index):
            other = self.seat_ids[other_index]
            if other == seat:
                continue
            if side == 1:
                pins[other] = other_good
            elif side == 0:
                pins[other] = other_evil
        if role == "Percival":
            ambiguous = {
                self.seat_ids[other_index]
                for other_index, other_role in enumerate(self.env.role_names)
                if str(other_role) in {"Merlin", "Morgana"}
            }
            merged = {"Merlin", "Morgana"}
            for other in self.seat_ids:
                if other == seat:
                    continue
                if other in ambiguous:
                    pins[other] = tuple(label for label in labels if label in merged)
                else:
                    pins[other] = tuple(label for label in labels if label not in merged)
        return pins

    def _seed_belief_spaces(self) -> None:
        labels, counts = self._labels_and_counts()
        self.public_space = ConstraintSpace.from_label_counts(
            self.seat_ids, counts, pinned_labels=None
        )
        self._focal_spaces: dict[str, ConstraintSpace] = {}
        for seat in self.seat_ids:
            pins = self._focal_pins(seat)
            self._focal_spaces[seat] = ConstraintSpace.from_label_counts(
                self.seat_ids, counts, pinned_labels=pins
            )

    def focal_space(self, seat_id: str) -> ConstraintSpace:
        return self._focal_spaces[str(seat_id)]

    @property
    def public_role_space(self) -> ConstraintSpace:
        return self.public_space

    @property
    def focal_role_spaces(self) -> Mapping[str, ConstraintSpace]:
        return dict(self._focal_spaces)

    @property
    def focal_spaces(self) -> Mapping[str, ConstraintSpace]:
        return self.focal_role_spaces

    def public_posterior(self) -> dict[str, dict[str, float]]:
        return self.public_space.marginals()

    def focal_posterior(self, seat_id: str) -> dict[str, dict[str, float]]:
        return self._focal_spaces[str(seat_id)].marginals()

    def constraint_history(self) -> tuple[SubsetCountConstraint, ...]:
        return tuple(self._constraints)

    @property
    def constraints(self) -> tuple[SubsetCountConstraint, ...]:
        return self.constraint_history()

    def _apply_public_task_constraint(
        self, team: Sequence[str], num_fails: int
    ) -> SubsetCountConstraint:
        constraint = SubsetCountConstraint(
            entities=frozenset(str(seat) for seat in team),
            target_labels=EVIL_LABELS,
            min_count=max(0, int(num_fails)),
            reason="Anonymous public task outcome.",
        )
        self._constraints.append(constraint)
        self.public_space.add_constraint(constraint)
        for space in self._focal_spaces.values():
            space.add_constraint(constraint)
        self.public_space = self._prune_dead_worlds(self.public_space)
        self._focal_spaces = {
            seat: self._prune_dead_worlds(space)
            for seat, space in self._focal_spaces.items()
        }
        return constraint

    @staticmethod
    def _prune_dead_worlds(space: ConstraintSpace) -> ConstraintSpace:
        if space.conflict_detected:
            return space
        mask = np.isfinite(space.log_weights)
        if bool(mask.all()):
            return space
        try:
            return space.conditioned_on_mask(mask)
        except ValueError:
            return space

    # -- Stage construction --------------------------------------------
    def _next_stage_step(self) -> int:
        step = self._next_step
        self._next_step += 1
        return step

    def _discussion_token(self) -> tuple[int, int]:
        return (int(self.env.round), int(self.env.turn))

    def belief_spaces(self, seat_id: str) -> dict[str, Any]:
        """Exposes the exact role spaces for generic runtime belief wiring."""
        seat = str(seat_id)
        if seat not in self._focal_spaces:
            raise KeyError(f"unknown seat {seat!r}")
        return {"public": self.public_space, "focal": self._focal_spaces[seat]}

    def _build_proposal_stage(self, step: int) -> StageSpec:
        leader = self.seat_ids[int(self.env.get_quest_leader())]
        action_ids = tuple(self._proposal_ids())
        return StageSpec(
            stage_id=f"proposal_r{self.env.round}_q{self.env.turn}_s{step}",
            kind="sequential",
            actor_ids=(leader,),
            action_ids=action_ids,
            terminal=False,
            metadata={
                "phase": _PHASE_PROPOSAL,
                "step": step,
                "quest": int(self.env.turn),
                "round": int(self.env.round),
                "team_size": int(self.env.get_team_size()),
                "leader": leader,
            },
        )

    def _build_team_vote_stage(self, step: int) -> StageSpec:
        team = tuple(
            self.seat_ids[int(member)] for member in sorted(self.env.get_current_quest_team())
        )
        return StageSpec(
            stage_id=f"team_vote_r{self.env.round}_q{self.env.turn}_s{step}",
            kind="simultaneous",
            actor_ids=self.seat_ids,
            action_ids=("approve", "reject"),
            terminal=False,
            metadata={
                "phase": _PHASE_TEAM_VOTE,
                "step": step,
                "quest": int(self.env.turn),
                "round": int(self.env.round),
                "team": team,
                "team_size": len(team),
            },
        )

    def _build_quest_vote_stage(self, step: int) -> StageSpec:
        team = tuple(
            self.seat_ids[int(member)] for member in sorted(self.env.get_current_quest_team())
        )
        return StageSpec(
            stage_id=f"quest_vote_q{self.env.turn}_r{self.env.round}_s{step}",
            kind="simultaneous",
            actor_ids=team,
            action_ids=("pass", "fail"),
            terminal=False,
            metadata={
                "phase": _PHASE_QUEST_VOTE,
                "step": step,
                "quest": int(self.env.turn),
                "round": int(self.env.round),
                "team": team,
                "team_size": len(team),
                "required_failures": int(
                    self.env.num_fails_for_quest[int(self.env.turn)]
                ),
            },
        )

    def _build_assassination_stage(self, step: int) -> StageSpec:
        assassin_index = int(self.env.get_assassin())
        assassin = self.seat_ids[assassin_index]
        action_ids = tuple(
            f"target:{self.seat_ids[index]}"
            for index in range(self.num_players)
            if index != assassin_index
        )
        return StageSpec(
            stage_id=f"assassination_s{step}",
            kind="sequential",
            actor_ids=(assassin,),
            action_ids=action_ids,
            terminal=True,
            metadata={
                "phase": _PHASE_ASSASSINATION,
                "step": step,
                "actors": [assassin],
            },
        )

    def _ensure_stage(self) -> StageSpec | None:
        if self.env.done:
            self._stage = None
            return None
        if self._stage is not None:
            return self._stage
        step = self._next_stage_step()
        if int(self.env.phase) == 0:
            token = self._discussion_token()
            if self._discussion_done_token != token:
                if not self._discussion_queue:
                    self._discussion_queue = list(self.seat_ids)
                seat = self._discussion_queue.pop(0)
                self._stage = StageSpec(
                    stage_id=(
                        f"discussion_r{self.env.round}_q{self.env.turn}_"
                        f"{seat}_s{step}"
                    ),
                    kind="sequential",
                    actor_ids=(seat,),
                    action_ids=("speak",),
                    terminal=False,
                    metadata={
                        "phase": _PHASE_DISCUSSION,
                        "step": step,
                        "quest": int(self.env.turn),
                        "round": int(self.env.round),
                        "team_size": int(self.env.get_team_size()),
                        "speech": True,
                        "discussion_token": token,
                    },
                )
            else:
                self._stage = self._build_proposal_stage(step)
        elif int(self.env.phase) == 1:
            self._stage = self._build_team_vote_stage(step)
        elif int(self.env.phase) == 2:
            self._stage = self._build_quest_vote_stage(step)
        elif int(self.env.phase) == 3:
            self._stage = self._build_assassination_stage(step)
        else:
            self._stage = None
        return self._stage

    def current_stage(self) -> StageSpec | None:
        return self._ensure_stage()

    def _proposal_ids(self) -> list[str]:
        team_size = int(self.env.get_team_size())
        leader_index = int(self.env.get_quest_leader())
        combos = list(itertools.combinations(range(self.num_players), team_size))
        combos.sort(key=lambda combo: (leader_index not in combo, combo))
        return ["propose:" + ",".join(str(member) for member in combo) for combo in combos]

    def sanitizer_for(self, actor_id: str, stage: StageSpec) -> AvalonDraftSanitizer:
        team_size = stage.metadata.get("team_size")
        return AvalonDraftSanitizer(
            num_players=self.num_players,
            team_size=None if team_size is None else int(team_size),
        )

    # -- Legal action construction -------------------------------------
    def _likelihoods_for_self_inclusion(
        self, *, self_included: bool, action_kind: str
    ) -> dict[str, float]:
        labels, _ = self._labels_and_counts()
        result: dict[str, float] = {}
        for label in labels:
            if label in EVIL_LABELS:
                base = 0.66 if self_included else 0.34
            else:
                base = 0.56 if self_included else 0.44
            if action_kind == "vote_approve":
                base = 0.72 if self_included else 0.40
                if label in EVIL_LABELS and not self_included:
                    base = 0.32
            elif action_kind == "vote_reject":
                base = 0.28 if self_included else 0.60
                if label in EVIL_LABELS and not self_included:
                    base = 0.68
            result[label] = max(0.01, min(0.99, base))
        return result

    # -- Outcome branch metadata ---------------------------------------
    def _good_successes(self) -> int:
        return sum(1 for result in self.env.quest_results if bool(result))

    def _failure_count(self) -> int:
        return sum(1 for result in self.env.quest_results if not bool(result))

    def _team_evil_count(self, team: Sequence[str]) -> int:
        return sum(
            1
            for member in team
            if not bool(self.env.is_good[self.seat_index(str(member))])
        )

    @staticmethod
    def _leaf_state(
        value: float,
        *,
        confidence: float = 0.7,
        support: float = 1.0,
        risk: float = 0.0,
    ) -> dict[str, float]:
        return {
            "value": float(value),
            "confidence": float(confidence),
            "support": float(support),
            "risk": float(risk),
        }

    @staticmethod
    def _team_failure_probability(
        evil_count: int,
        required_failures: int,
        *,
        sabotage_rate: float = 0.6,
    ) -> float:
        evil = max(0, int(evil_count))
        required = max(1, int(required_failures))
        if evil <= 0 or required > evil:
            return 0.0
        survival = 0.0
        for failures in range(required):
            survival += (
                math.comb(evil, failures)
                * (float(sabotage_rate) ** failures)
                * ((1.0 - float(sabotage_rate)) ** (evil - failures))
            )
        return max(0.0, min(1.0, 1.0 - survival))

    def _approved_team_value(
        self,
        *,
        actor_is_good: bool,
        team_evil_count: int,
        required_failures: int,
    ) -> float:
        fail_probability = self._team_failure_probability(
            team_evil_count, required_failures
        )
        if actor_is_good:
            return (1.0 - fail_probability) * 1.0 + fail_probability * 0.2
        return (1.0 - fail_probability) * 0.2 + fail_probability * 0.9

    def _rejection_continuation_value(self) -> float:
        round_index = int(self.env.round)
        return max(0.15, 0.55 - 0.09 * float(round_index))

    def _proposal_approval_probability(self, actor: str, team: Sequence[str]) -> float:
        if int(self.env.round) >= int(self.env.config.MAX_ROUNDS) - 1:
            return 1.0
        return 0.55 if actor in team else 0.45

    def _proposal_branches(
        self,
        *,
        actor: str,
        team: Sequence[str],
        approval_probability: float,
    ) -> tuple[dict[str, Any], ...]:
        good_successes = self._good_successes()
        failures = self._failure_count()
        team_evil_count = self._team_evil_count(team)
        all_good_team = team_evil_count == 0
        required_failures = int(
            self.env.num_fails_for_quest[min(int(self.env.turn), len(self.env.num_fails_for_quest) - 1)]
        )
        actor_is_good = bool(self.env.is_good[self.seat_index(actor)])
        approved_terminal = bool(good_successes == 2 and all_good_team)
        if failures == 2 and team_evil_count >= required_failures:
            approved_terminal = True
        approved_value = self._approved_team_value(
            actor_is_good=actor_is_good,
            team_evil_count=team_evil_count,
            required_failures=required_failures,
        )
        rejected_value = self._rejection_continuation_value()
        approved_probability = max(0.0, min(1.0, float(approval_probability)))
        return (
            {
                "outcome": "approved",
                "probability": approved_probability,
                "terminal": approved_terminal,
                "leaf": self._leaf_state(
                    approved_value,
                    confidence=1.0 if all_good_team else 0.65,
                ),
                "match_point": bool(good_successes == 2),
            },
            {
                "outcome": "rejected",
                "probability": 1.0 - approved_probability,
                "terminal": False,
                "leaf": self._leaf_state(rejected_value, confidence=0.6),
                "match_point": bool(good_successes == 2),
            },
        )

    def _vote_branches(
        self,
        *,
        actor: str,
        team: Sequence[str],
        approved_action: bool,
        approval_probability: float,
    ) -> tuple[dict[str, Any], ...]:
        good_successes = self._good_successes()
        failures = self._failure_count()
        team_evil_count = self._team_evil_count(team)
        all_good_team = team_evil_count == 0
        required_failures = int(
            self.env.num_fails_for_quest[min(int(self.env.turn), len(self.env.num_fails_for_quest) - 1)]
        )
        actor_is_good = bool(self.env.is_good[self.seat_index(actor)])
        approved_terminal = bool(good_successes == 2 and all_good_team)
        if failures == 2 and team_evil_count >= required_failures:
            approved_terminal = True
        approved_value = self._approved_team_value(
            actor_is_good=actor_is_good,
            team_evil_count=team_evil_count,
            required_failures=required_failures,
        )
        rejected_value = self._rejection_continuation_value()
        approved_probability = max(0.0, min(1.0, float(approval_probability)))
        return (
            {
                "outcome": "approved",
                "probability": approved_probability,
                "terminal": approved_terminal,
                "leaf": self._leaf_state(
                    approved_value,
                    confidence=1.0 if all_good_team else 0.65,
                ),
                "match_point": bool(good_successes == 2),
                "ballot": bool(approved_action),
            },
            {
                "outcome": "rejected",
                "probability": 1.0 - approved_probability,
                "terminal": False,
                "leaf": self._leaf_state(rejected_value, confidence=0.6),
                "match_point": bool(good_successes == 2),
                "ballot": bool(approved_action),
            },
        )

    def _quest_branches(
        self,
        *,
        actor: str,
        team: Sequence[str],
        success_action: bool,
        team_evil_count: int,
        required_failures: int,
    ) -> tuple[dict[str, Any], ...]:
        good_successes = self._good_successes()
        failures = self._failure_count()
        actor_is_good = bool(self.env.is_good[self.seat_index(actor)])
        if actor_is_good:
            success_probability = 1.0 if success_action else 0.15
        else:
            success_probability = 0.15 if success_action else 0.85
        if team_evil_count == 0 and success_action:
            success_probability = 1.0
        success_probability = max(0.0, min(1.0, float(success_probability)))
        success_terminal = bool(good_successes == 2)
        failure_terminal = bool(failures == 2)
        success_value = 1.0 if actor_is_good else 0.2
        failure_value = 0.2 if actor_is_good else 0.9
        return (
            {
                "outcome": "quest_success",
                "probability": success_probability,
                "terminal": success_terminal,
                "leaf": self._leaf_state(
                    success_value,
                    confidence=1.0 if team_evil_count == 0 else 0.65,
                ),
                "match_point": bool(good_successes == 2),
                "ballot": bool(success_action),
            },
            {
                "outcome": "quest_failure",
                "probability": 1.0 - success_probability,
                "terminal": failure_terminal,
                "leaf": self._leaf_state(failure_value, confidence=0.65),
                "match_point": bool(failures == 2),
                "ballot": bool(success_action),
            },
        )

    def _proposal_candidate(self, actor: str, action_id: str, stage: StageSpec) -> ActionCandidate:
        team = tuple(
            self.seat_ids[int(part)] for part in action_id.split(":", 1)[1].split(",") if part
        )
        self_included = actor in team
        likelihoods = self._likelihoods_for_self_inclusion(
            self_included=self_included, action_kind="proposal"
        )
        summary = (
            f"{actor} proposes team {[self.seat_index(seat) for seat in team]} "
            f"for task {int(self.env.turn) + 1}."
        )
        return ActionCandidate(
            action_id=action_id,
            actor_id=actor,
            label="Propose team " + ", ".join(seat.replace("seat_", "") for seat in team),
            public_observation={
                "summary": summary,
                "public_label_likelihoods": likelihoods,
                "team": list(team),
                "leader": actor,
                "quest": int(self.env.turn),
                "action_observations": [
                    {
                        "actor_id": actor,
                        "action": action_id,
                        "legal_actions": list(stage.action_ids),
                        "public_label_likelihoods": likelihoods,
                        "context": {
                            "team": list(team),
                            "quest": int(self.env.turn),
                            "round": int(self.env.round),
                        },
                    }
                ],
            },
            outcome_branches=self._proposal_branches(
                actor=actor,
                team=team,
                approval_probability=self._proposal_approval_probability(actor, team),
            ),
            catastrophic=bool(
                not bool(self.env.is_good[self.seat_index(actor)])
                and self._good_successes() == 2
                and self._team_evil_count(team) == 0
            ),
            metadata={
                "phase": _PHASE_PROPOSAL,
                "team": list(team),
                "team_size": len(team),
                "quest": int(self.env.turn),
                "round": int(self.env.round),
            },
        )

    def _team_vote_candidate(
        self, actor: str, action_id: str, stage: StageSpec
    ) -> ActionCandidate:
        team = tuple(str(member) for member in stage.metadata.get("team", ()))
        approved = action_id == "approve"
        self_included = actor in team
        likelihoods = self._likelihoods_for_self_inclusion(
            self_included=self_included,
            action_kind="vote_approve" if approved else "vote_reject",
        )
        summary = f"{actor} {'approves' if approved else 'rejects'} the current team."
        approval_probability = 0.62 if actor in team else 0.50
        return ActionCandidate(
            action_id=action_id,
            actor_id=actor,
            label="Approve" if approved else "Reject",
            public_observation={
                "summary": summary,
                "public_label_likelihoods": likelihoods,
                "team": list(team),
                "approval_probability": approval_probability,
                "action_observations": [
                    {
                        "actor_id": actor,
                        "action": action_id,
                        "legal_actions": ["approve", "reject"],
                        "public_label_likelihoods": likelihoods,
                        "approval": bool(approved),
                        "context": {
                            "team": list(team),
                            "quest": int(self.env.turn),
                            "round": int(self.env.round),
                        },
                    }
                ],
            },
            outcome_branches=self._vote_branches(
                actor=actor,
                team=team,
                approved_action=approved,
                approval_probability=(
                    1.0
                    if int(self.env.round) >= int(self.env.config.MAX_ROUNDS) - 1
                    else (0.55 if approved else 0.45)
                ),
            ),
            catastrophic=bool(
                approved
                and not bool(self.env.is_good[self.seat_index(actor)])
                and self._good_successes() == 2
                and self._team_evil_count(team) == 0
            ),
            metadata={
                "phase": _PHASE_TEAM_VOTE,
                "team": list(team),
                "ballot": 1 if approved else 0,
                "quest": int(self.env.turn),
                "round": int(self.env.round),
            },
        )

    def _quest_vote_candidate(
        self, actor: str, action_id: str, stage: StageSpec
    ) -> ActionCandidate:
        team = tuple(str(member) for member in stage.metadata.get("team", ()))
        success = action_id == "pass"
        return ActionCandidate(
            action_id=action_id,
            actor_id=actor,
            label="Success card" if success else "Failure card",
            public_observation={
                "summary": f"{actor} casts an anonymous task card.",
                "secret": True,
            },
            outcome_branches=self._quest_branches(
                actor=actor,
                team=team,
                success_action=success,
                team_evil_count=self._team_evil_count(team),
                required_failures=int(self.env.num_fails_for_quest[int(self.env.turn)]),
            ),
            catastrophic=bool(
                (
                    not bool(self.env.is_good[self.seat_index(actor)])
                    and success
                    and self._good_successes() == 2
                )
                or (
                    bool(self.env.is_good[self.seat_index(actor)])
                    and not success
                    and self._failure_count() == 2
                )
            ),
            metadata={
                "phase": _PHASE_QUEST_VOTE,
                "team": list(team),
                "card": 1 if success else 0,
                "quest": int(self.env.turn),
                "round": int(self.env.round),
                "required_failures": int(
                    self.env.num_fails_for_quest[int(self.env.turn)]
                ),
                "coordination": {
                    "required_failures": int(
                        self.env.num_fails_for_quest[int(self.env.turn)]
                    ),
                    "on_team": list(team),
                    "fail_action": "fail",
                    "pass_action": "pass",
                },
            },
        )

    def _assassination_candidate(
        self, actor: str, action_id: str, stage: StageSpec
    ) -> ActionCandidate:
        target = action_id.split(":", 1)[1]
        return ActionCandidate(
            action_id=action_id,
            actor_id=actor,
            label=f"Identify {target}",
            public_observation={
                "summary": f"{actor} makes a terminal identification choice.",
                "public_label_likelihoods": {
                    label: (0.55 if label in EVIL_LABELS else 0.45)
                    for label in self._labels_and_counts()[0]
                },
            },
            terminal=True,
            outcome_branches=(
                {
                    "probability": 1.0,
                    "terminal": True,
                    "leaf": {"value": 0.0, "confidence": 0.5, "support": 1.0},
                },
            ),
            metadata={
                "phase": _PHASE_ASSASSINATION,
                "target": target,
                "terminal": True,
            },
        )

    def legal_actions(self, actor_id: str, stage: StageSpec) -> tuple[ActionCandidate, ...]:
        actor = str(actor_id)
        phase = str(stage.metadata.get("phase", ""))
        if phase == _PHASE_DISCUSSION:
            return (
                ActionCandidate(
                    action_id="speak",
                    actor_id=actor,
                    label="Speak to the table",
                    public_observation={"summary": f"{actor} addresses the table."},
                    metadata={
                        "phase": _PHASE_DISCUSSION,
                        "quest": int(self.env.turn),
                        "round": int(self.env.round),
                    },
                ),
            )
        if phase == _PHASE_PROPOSAL:
            return tuple(
                self._proposal_candidate(actor, action_id, stage)
                for action_id in self._proposal_ids()
            )
        if phase == _PHASE_TEAM_VOTE:
            return tuple(
                self._team_vote_candidate(actor, action_id, stage)
                for action_id in ("approve", "reject")
            )
        if phase == _PHASE_QUEST_VOTE:
            is_good = bool(self.env.is_good[self.seat_index(actor)])
            quest_actions = ("pass",) if is_good else ("pass", "fail")
            return tuple(
                self._quest_vote_candidate(actor, action_id, stage)
                for action_id in quest_actions
            )
        if phase == _PHASE_ASSASSINATION:
            return tuple(
                self._assassination_candidate(actor, action_id, stage)
                for action_id in stage.action_ids
            )
        return ()

    # -- Apply / transitions -------------------------------------------
    def _record_counter(self, seat: str, key: str, amount: int = 1) -> None:
        self._metrics[seat]["counters"][key] += int(amount)

    def _speech_event(
        self, decision: TurnDecision, step: int, *, text_override: str | None = None
    ) -> ObservationEvent:
        actor = str(decision.actor_id)
        text = str(decision.public_text or "") if text_override is None else str(text_override)
        digest = hashlib.sha1(f"{step}:{actor}:{text}".encode()).hexdigest()[:12]
        return ObservationEvent(
            event_id=f"speech_{step}_{digest}",
            step=step,
            kind="public_speech",
            actor_id=actor,
            summary=text or f"{actor} chooses not to add a statement.",
            scope="public",
            payload={
                "speaker": actor,
                "speech": text,
                "step": step,
            },
        )

    def _apply_discussion(
        self, decisions: Sequence[TurnDecision], stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        events: list[ObservationEvent] = []
        team_size = stage.metadata.get("team_size")
        sanitizer = AvalonDraftSanitizer(
            self.num_players,
            None if team_size is None else int(team_size),
        )
        for decision in decisions:
            actor = str(decision.actor_id)
            public_text = sanitizer.sanitize_unconditional(decision.public_text or "")
            events.append(
                self._speech_event(decision, step, text_override=public_text)
            )
            self._record_counter(actor, "speech_actions")
        if not self._discussion_queue:
            self._discussion_done_token = self._discussion_token()
        _ = stage
        return events

    def _parse_team(self, decision: TurnDecision) -> tuple[str, ...]:
        metadata_team = decision.metadata.get("team")
        if isinstance(metadata_team, Sequence) and not isinstance(metadata_team, (str, bytes)):
            members = [str(member) for member in metadata_team]
        elif decision.action_id and decision.action_id.startswith("propose:"):
            members = [
                self.seat_ids[int(part)]
                for part in decision.action_id.split(":", 1)[1].split(",")
                if part
            ]
        else:
            raise ValueError("team proposal decision has no roster")
        return tuple(dict.fromkeys(members))

    def _apply_proposal(
        self, decisions: Sequence[TurnDecision], stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        if len(decisions) != 1:
            raise ValueError("team proposal requires exactly one decision")
        decision = decisions[0]
        actor = str(decision.actor_id)
        team = self._parse_team(decision)
        indices = [self.seat_index(member) for member in team]
        self.env.choose_quest_team(indices, self.env.get_quest_leader())
        quest = int(stage.metadata.get("quest", self.env.turn))
        if actor not in team:
            self._record_counter(actor, "self_excluding_proposals")
        self._record_counter(actor, "proposals")
        team_numbers = sorted(int(member) for member in indices)
        return [
            ObservationEvent(
                event_id=f"proposal_{step}",
                step=step,
                kind="team_proposal",
                actor_id=actor,
                summary=(
                    f"{actor} proposes team {team_numbers} for task {quest + 1}."
                ),
                scope="public",
                payload={
                    "leader": actor,
                    "team": team_numbers,
                    "quest": quest,
                    "round": int(stage.metadata.get("round", self.env.round)),
                    "action_observations": [
                        {
                            "actor_id": actor,
                            "action": decision.action_id,
                            "legal_actions": list(stage.action_ids),
                            "public_label_likelihoods": self._likelihoods_for_self_inclusion(
                                self_included=actor in team,
                                action_kind="proposal",
                            ),
                            "context": {
                                "team": team_numbers,
                                "quest": quest,
                                "round": int(
                                    stage.metadata.get("round", self.env.round)
                                ),
                            },
                        }
                    ],
                },
            )
        ]

    def _apply_team_vote(
        self, decisions: Sequence[TurnDecision], stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        by_actor = {str(decision.actor_id): decision for decision in decisions}
        ballots: dict[str, int] = {}
        for seat in self.seat_ids:
            decision = by_actor.get(seat)
            if decision is None:
                raise ValueError(f"missing public ballot from {seat}")
            if decision.action_id not in {"approve", "reject"}:
                raise ValueError(f"invalid public ballot {decision.action_id!r} from {seat}")
            ballots[seat] = 1 if decision.action_id == "approve" else 0
            self._record_counter(seat, "team_votes")
        result = self.env.gather_team_votes(
            [ballots[seat] for seat in self.seat_ids]
        )
        _phase, _done, approved = result
        team = tuple(str(member) for member in stage.metadata.get("team", ()))
        action_observations = [
            {
                "actor_id": seat,
                "action": "approve" if ballots[seat] else "reject",
                "legal_actions": ["approve", "reject"],
                "public_label_likelihoods": self._likelihoods_for_self_inclusion(
                    self_included=seat in team,
                    action_kind="vote_approve" if ballots[seat] else "vote_reject",
                ),
                "approval": bool(ballots[seat]),
                "context": {
                    "team": list(team),
                    "quest": int(stage.metadata.get("quest", 0)),
                    "round": int(stage.metadata.get("round", 0)),
                    "approved": bool(approved),
                },
            }
            for seat in self.seat_ids
        ]
        return [
            ObservationEvent(
                event_id=f"team_vote_{step}",
                step=step,
                kind="team_vote",
                actor_id=None,
                summary=(
                    f"Public ballots {list(ballots.values())} "
                    f"{'accepted' if approved else 'rejected'} the team."
                ),
                scope="public",
                payload={
                    "ballots": ballots,
                    "approved": bool(approved),
                    "team": list(team),
                    "quest": int(stage.metadata.get("quest", 0)),
                    "round": int(stage.metadata.get("round", 0)),
                    "action_observations": action_observations,
                },
            )
        ]

    def _apply_quest_vote(
        self, decisions: Sequence[TurnDecision], stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        team = tuple(str(member) for member in stage.metadata.get("team", ()))
        by_actor = {str(decision.actor_id): decision for decision in decisions}
        votes: list[int] = []
        for seat in team:
            decision = by_actor.get(seat)
            if decision is None:
                raise ValueError(f"missing task card from {seat}")
            if decision.action_id not in {"pass", "fail"}:
                raise ValueError(f"invalid task card {decision.action_id!r} from {seat}")
            if bool(self.env.is_good[self.seat_index(seat)]) and decision.action_id != "pass":
                raise ValueError(f"good seat {seat} cannot play fail card")
            card = 1 if decision.action_id == "pass" else 0
            votes.append(card)
            self._record_counter(seat, "quest_votes")
            if card == 0:
                self._record_counter(seat, "fail_votes")
        quest_before = int(stage.metadata.get("quest", self.env.turn))
        required = int(
            stage.metadata.get(
                "required_failures",
                self.env.num_fails_for_quest[min(quest_before, len(self.env.num_fails_for_quest) - 1)],
            )
        )
        _phase, _done, success, num_fails = self.env.gather_quest_votes(votes)
        if required == 1 and int(num_fails) >= 2:
            for seat, card in zip(team, votes, strict=True):
                if card == 0:
                    self._record_counter(seat, "double_fail_quests")
        self._apply_public_task_constraint(team, int(num_fails))
        self._record_belief_queries(quest_before)
        constraint_payload = {
            "entities": list(team),
            "target_labels": sorted(EVIL_LABELS),
            "min_count": int(num_fails),
        }
        return [
            ObservationEvent(
                event_id=f"quest_outcome_{step}",
                step=step,
                kind="quest_outcome",
                actor_id=None,
                summary=(
                    f"Task {quest_before + 1} with team "
                    f"{[self.seat_index(member) for member in team]} resolved with "
                    f"{int(num_fails)} failure card(s): "
                    f"{'success' if success else 'failure'}."
                ),
                scope="public",
                payload={
                    "quest": quest_before,
                    "team": list(team),
                    "num_fails": int(num_fails),
                    "success": bool(success),
                    "subset_constraint": constraint_payload,
                },
            )
        ]

    def _apply_assassination(
        self, decisions: Sequence[TurnDecision], stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        if len(decisions) != 1:
            raise ValueError("terminal identification requires exactly one decision")
        decision = decisions[0]
        actor = str(decision.actor_id)
        target = decision.action_id.split(":", 1)[1] if decision.action_id else ""
        if target not in self.seat_ids:
            target = str(decision.metadata.get("target", ""))
        if target not in self.seat_ids:
            raise ValueError("terminal identification has no valid target")
        target_index = self.seat_index(target)
        successful = int(self.env.roles[target_index]) == 0
        self.env.choose_assassination_target(self.seat_index(actor), target_index)
        self._record_counter(actor, "terminal_identifications")
        if successful:
            self._record_counter(actor, "terminal_identification_hits")
        _ = stage
        return [
            ObservationEvent(
                event_id=f"terminal_{step}",
                step=step,
                kind="terminal_identification",
                actor_id=actor,
                summary=(
                    f"{actor} makes a terminal identification choice targeting {target}; "
                    f"the match ends with {'good' if bool(self.env.good_victory) else 'evil'} victory."
                ),
                scope="public",
                payload={
                    "actor": actor,
                    "target": target,
                    "good_victory": bool(self.env.good_victory),
                },
            )
        ]

    def apply(self, decisions: Sequence[TurnDecision]) -> tuple[ObservationEvent, ...]:
        stage = self._stage or self.current_stage()
        if stage is None:
            raise ValueError("no active stage")
        step = int(stage.metadata.get("step", self._next_step))
        actor_set = set(stage.actor_ids)
        actual = {str(decision.actor_id) for decision in decisions}
        if actual != actor_set:
            raise ValueError(
                f"stage {stage.stage_id!r} expected decisions from {sorted(actor_set)}, "
                f"got {sorted(actual)}"
            )
        phase = str(stage.metadata.get("phase", ""))
        if phase == _PHASE_DISCUSSION:
            events = self._apply_discussion(decisions, stage, step)
        elif phase == _PHASE_PROPOSAL:
            events = self._apply_proposal(decisions, stage, step)
        elif phase == _PHASE_TEAM_VOTE:
            events = self._apply_team_vote(decisions, stage, step)
        elif phase == _PHASE_QUEST_VOTE:
            events = self._apply_quest_vote(decisions, stage, step)
        elif phase == _PHASE_ASSASSINATION:
            events = self._apply_assassination(decisions, stage, step)
        else:
            raise ValueError(f"unsupported stage phase {phase!r}")
        self._stage = None
        return tuple(events)

    # -- Calibrated per-round belief queries ----------------------------
    def _record_belief_queries(self, quest: int) -> None:
        """Scores current focal posteriors against truth without timeline writes."""
        roles = self.seat_roles()
        factions = self.seat_factions()
        labels, _counts = self._labels_and_counts()
        has_merlin = "Merlin" in labels
        for observer in self.seat_ids:
            marginals = self._focal_spaces[observer].marginals()
            count = 0
            brier_total = 0.0
            for target in self.seat_ids:
                if target == observer:
                    continue
                probabilities = marginals.get(target, {})
                evil_probability = sum(
                    float(probabilities.get(label, 0.0)) for label in EVIL_LABELS
                )
                side_truth = 1.0 if factions[target] == "evil" else 0.0
                side_brier = (evil_probability - side_truth) ** 2
                self.belief_queries.append(
                    {
                        "round": int(self.env.round),
                        "quest": int(quest),
                        "observer": observer,
                        "target": target,
                        "kind": "side",
                        "prediction": float(evil_probability),
                        "truth": float(side_truth),
                        "brier": float(side_brier),
                    }
                )
                count += 1
                brier_total += side_brier
                if has_merlin:
                    merlin_probability = float(probabilities.get("Merlin", 0.0))
                    merlin_truth = 1.0 if roles[target] == "Merlin" else 0.0
                    merlin_brier = (merlin_probability - merlin_truth) ** 2
                    self.belief_queries.append(
                        {
                            "round": int(self.env.round),
                            "quest": int(quest),
                            "observer": observer,
                            "target": target,
                            "kind": "Merlin",
                            "prediction": float(merlin_probability),
                            "truth": float(merlin_truth),
                            "brier": float(merlin_brier),
                        }
                    )
                    count += 1
                    brier_total += merlin_brier
            state = self._metrics[observer]
            state["brier_count"] = int(state["brier_count"]) + count
            state["brier_sum"] = float(state["brier_sum"]) + brier_total

    def belief_query_history(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(row) for row in self.belief_queries)

    def brier_scores_by_seat(self) -> dict[str, float | None]:
        return {
            seat: (
                float(metrics["brier_sum"]) / int(metrics["brier_count"])
                if int(metrics["brier_count"])
                else None
            )
            for seat, metrics in self._metrics.items()
        }

    # -- Seat-scoped metrics -------------------------------------------
    def _winner(self) -> str | None:
        return self.winner_side()

    def seat_metrics(self) -> Mapping[str, SeatMatchMetrics]:
        winner = self._winner()
        metrics: dict[str, SeatMatchMetrics] = {}
        for seat in self.seat_ids:
            state = self._metrics[seat]
            wins = losses = draws = 0
            if winner is not None:
                if str(state["side"]) == winner:
                    wins = 1
                else:
                    losses = 1
            metrics[seat] = SeatMatchMetrics(
                seat_id=seat,
                role_label=str(state["role_label"]),
                side=str(state["side"]),  # type: ignore[arg-type]
                games=1,
                wins=wins,
                losses=losses,
                draws=draws,
                counters=dict(state["counters"]),
                sums={str(key): float(value) for key, value in dict(state["sums"]).items()},
                brier_count=int(state["brier_count"]),
                brier_sum=float(state["brier_sum"]),
            )
        return metrics

    # -- Deterministic role queries for evaluation ----------------------
    def role_truth(self) -> dict[str, str]:
        return self.seat_roles()

    def side_truth(self) -> dict[str, str]:
        return self.seat_factions()


__all__ = [
    "AvalonEnvPlugin",
    "EVIL_LABELS",
    "GOOD_LABELS",
    "ROLE_ORDER",
]
