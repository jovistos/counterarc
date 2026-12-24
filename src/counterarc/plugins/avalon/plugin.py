"""Avalon ``EpisodeEnv`` v2 implementation.

The plugin maps the vendored rules state machine onto the typed CounterArc v2
stage/observation/action contracts.  It owns only rules-facing state: role
visibility events, public transcripts, anonymous task constraints, and strictly
seat-scoped match statistics.  Per-seat private worlds stay in the agents.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.core.channels import ChannelSpec, SeatOutcome, StageSpec, TurnDecision
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    BeliefView,
    CommitmentEffectSpec,
    EpistemicSeed,
    FragileRoleSurvivalSpec,
    GoalOption,
    GroupSpaceSpec,
    ObservationEvent,
    OutcomeBranchSpec,
    PointLeafSpec,
    QuotaCoordinationSpec,
    RelationalClaimOp,
    SubsetConstraintOp,
    SubsetCountLikelihoodOp,
    SubsetProbabilityTarget,
    SubsetThresholdLeafSpec,
    SubsetZeroGuard,
    extract_relational_stances,
)
from counterarc.core.topology import GameTopology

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

    def seat_sides(self) -> dict[str, str]:
        """Legacy side labels (``good``/``evil``) used in domain annotations."""
        return {
            seat: ("good" if bool(self.env.is_good[index]) else "evil")
            for index, seat in enumerate(self.seat_ids)
        }

    def seat_factions(self) -> dict[str, str]:
        """Topology faction ids (``resistance``/``spies``) for every seat."""
        return self.seat_faction_ids()

    def seat_faction_ids(self) -> dict[str, str]:
        """Topology faction ids (``resistance``/``spies``) for every seat."""
        return {
            seat: ("resistance" if side == "good" else "spies")
            for seat, side in self.seat_sides().items()
        }

    def topology(self) -> GameTopology:
        return GameTopology(
            payoff_kind="team_zero_sum",
            factions=("resistance", "spies"),
            seat_factions=self.seat_faction_ids(),
            utility_unit="win_share",
            baseline_utility=0.5,
            raw_utility_bounds=(0.0, 1.0),
        )

    def seat_roles(self) -> dict[str, str]:
        return {
            seat: str(self.env.role_names[index])
            for index, seat in enumerate(self.seat_ids)
        }

    def ground_truth_labels(self) -> Mapping[str, str]:
        return self.seat_roles()

    def coarse_ground_truth_labels(self) -> Mapping[str, frozenset[str]]:
        """Coarse faction/side label sets for binary alignment (Side Brier) scoring."""
        sides = self.seat_sides()
        good_set = GOOD_LABELS | frozenset({"good", "resistance"})
        evil_set = EVIL_LABELS | frozenset({"evil", "spies"})
        return {
            seat: (good_set if sides[seat] == "good" else evil_set)
            for seat in self.seat_ids
        }

    def winner_faction(self) -> str | None:
        if not self.env.done:
            return None
        return "resistance" if bool(self.env.good_victory) else "spies"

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
        sides = self.seat_sides()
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
                    metadata={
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
                "secret_terms": ["hidden teammate", "informed evil"],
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
                    metadata=visible_payload,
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
                        metadata={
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
                        metadata={
                            "kind": "two_role_ambiguity",
                            "candidates": ambiguous,
                            "label_pair": ["Merlin", "Morgana"],
                            "secret_terms": ["Merlin", "Morgana"],
                        },
                    )
                )
        self._night_events = tuple(events)

    def initial_observations(self) -> tuple[ObservationEvent, ...]:
        return self._night_events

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
        roles = self.seat_roles()
        sides = self.seat_sides()
        self._informed_evil_members: tuple[str, ...] = tuple(
            seat
            for seat in self.seat_ids
            if sides[seat] == "evil" and roles[seat] != "Oberon"
        )
        self._informed_evil_group_space: ConstraintSpace | None = None
        if len(self._informed_evil_members) > 1:
            informed_evil_labels = tuple(
                label
                for label in labels
                if label in EVIL_LABELS and label != "Oberon"
            )
            outside_labels = tuple(
                label
                for label in labels
                if label in GOOD_LABELS or label == "Oberon"
            )
            member_set = set(self._informed_evil_members)
            group_pins = {
                seat: (informed_evil_labels if seat in member_set else outside_labels)
                for seat in self.seat_ids
            }
            self._informed_evil_group_space = ConstraintSpace.from_label_counts(
                self.seat_ids, counts, pinned_labels=group_pins
            )

    def group_space_specs(self, seat_id: str) -> tuple[GroupSpaceSpec, ...]:
        """Returns typed auxiliary group belief spaces for ``seat_id``."""
        seat = str(seat_id)
        if seat not in self._focal_spaces:
            raise KeyError(f"unknown seat {seat!r}")
        if (
            self._informed_evil_group_space is not None
            and seat in self._informed_evil_members
        ):
            return (
                GroupSpaceSpec(
                    space_id="group:informed_evil",
                    space=self._informed_evil_group_space,
                    members=frozenset(self._informed_evil_members),
                    kind="own",
                    role="ally_audience",
                ),
            )
        if not bool(self.env.is_good[self.seat_index(seat)]):
            return ()
        focal_marginals = self._focal_spaces[seat].marginals()
        known_evil = tuple(
            other
            for other in self.seat_ids
            if other != seat
            and sum(
                float(focal_marginals.get(other, {}).get(label, 0.0))
                for label in EVIL_LABELS
            )
            >= 1.0 - 1e-9
        )
        if not known_evil:
            return ()
        labels, counts = self._labels_and_counts()
        if (
            self._informed_evil_group_space is not None
            and counts.get("Mordred", 0) == 0
            and counts.get("Oberon", 0) == 0
            and set(known_evil) == set(self._informed_evil_members)
        ):
            return (
                GroupSpaceSpec(
                    space_id="projected:informed_evil",
                    space=self._informed_evil_group_space,
                    members=frozenset(self._informed_evil_members),
                    kind="projected",
                    role="adversary_observer",
                    blend_weight=0.5,
                ),
            )
        evil_labels = tuple(label for label in labels if label in EVIL_LABELS)
        proj_pins = {other: evil_labels for other in known_evil}
        proj_space = ConstraintSpace.from_label_counts(
            self.seat_ids, counts, pinned_labels=proj_pins
        )
        return (
            GroupSpaceSpec(
                space_id="projected:informed_evil",
                space=proj_space,
                members=frozenset(known_evil),
                kind="projected",
                role="adversary_observer",
                blend_weight=0.5,
            ),
        )

    def epistemic_seed(self, seat_id: str) -> EpistemicSeed:
        """Cheap, read-only initial belief seed for one seat."""
        seat = str(seat_id)
        if seat not in self._focal_spaces:
            raise KeyError(f"unknown seat {seat!r}")
        return EpistemicSeed(
            public_space=self.public_space,
            focal_space=self._focal_spaces[seat],
            group_spaces=self.group_space_specs(seat),
            fact_predicates=FACT_PREDICATES,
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

    def _record_public_task_constraint(
        self,
        team: Sequence[str],
        num_fails: int,
    ) -> SubsetCountConstraint:
        clean_team = tuple(str(seat) for seat in team)
        observed = max(0, int(num_fails))
        constraint = SubsetCountConstraint(
            entities=frozenset(clean_team),
            target_labels=EVIL_LABELS,
            min_count=observed,
            reason="Anonymous public task outcome.",
        )
        self._constraints.append(constraint)
        return constraint

    def initial_belief_spaces(self, seat_id: str) -> dict[str, Any]:
        """Exposes initial seed role spaces for generic runtime belief wiring."""
        seat = str(seat_id)
        if seat not in self._focal_spaces:
            raise KeyError(f"unknown seat {seat!r}")
        return {
            "public": self.public_space,
            "focal": self._focal_spaces[seat],
            "groups": self.group_space_specs(seat),
        }

    belief_spaces = initial_belief_spaces

    def _next_stage_step(self) -> int:
        step = self._next_step
        self._next_step += 1
        return step

    def _discussion_token(self) -> tuple[int, int]:
        return (int(self.env.round), int(self.env.turn))

    def _build_proposal_stage(self, step: int) -> StageSpec:
        leader = self.seat_ids[int(self.env.get_quest_leader())]
        action_ids = tuple(self._proposal_ids())
        return StageSpec(
            stage_id=f"proposal_r{self.env.round}_q{self.env.turn}_s{step}",
            step=step,
            kind="sequential",
            modality="action",
            actor_ids=(leader,),
            action_ids=action_ids,
            terminal=False,
            calibration_timing="none",
            domain_context={
                "phase": _PHASE_PROPOSAL,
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
            step=step,
            kind="simultaneous",
            modality="action",
            actor_ids=self.seat_ids,
            action_ids=("approve", "reject"),
            terminal=False,
            calibration_timing="none",
            domain_context={
                "phase": _PHASE_TEAM_VOTE,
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
            step=step,
            kind="simultaneous",
            modality="action",
            actor_ids=team,
            action_ids=("pass", "fail"),
            terminal=False,
            calibration_timing="post_observe",
            domain_context={
                "phase": _PHASE_QUEST_VOTE,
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
            step=step,
            kind="sequential",
            modality="action",
            actor_ids=(assassin,),
            action_ids=action_ids,
            # The terminal flag is on the action candidate, not the stage: the
            # driver must still call apply() to resolve the identification.
            terminal=False,
            calibration_timing="none",
            domain_context={
                "phase": _PHASE_ASSASSINATION,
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
                    step=step,
                    kind="sequential",
                    modality="communication",
                    actor_ids=(seat,),
                    action_ids=("speak",),
                    channel=ChannelSpec(
                        channel_id="discussion",
                        scope="public",
                        mandatory=True,
                    ),
                    terminal=False,
                    calibration_timing="none",
                    domain_context={
                        "phase": _PHASE_DISCUSSION,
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

    def advance_chance(self, stage: StageSpec) -> tuple[ObservationEvent, ...]:
        _ = stage
        return ()

    def _proposal_ids(self) -> list[str]:
        team_size = int(self.env.get_team_size())
        leader_index = int(self.env.get_quest_leader())
        combos = list(itertools.combinations(range(self.num_players), team_size))
        combos.sort(key=lambda combo: (leader_index not in combo, combo))
        return ["propose:" + ",".join(str(member) for member in combo) for combo in combos]

    def sanitizer_for(self, actor_id: str, stage: StageSpec) -> AvalonDraftSanitizer:
        _ = actor_id
        team_size = stage.domain_context.get("team_size")
        return AvalonDraftSanitizer(
            num_players=self.num_players,
            team_size=None if team_size is None else int(team_size),
        )

    # -- Legal action construction -------------------------------------
    def _public_team_taint_stats(
        self,
        actor: str,
        team: Sequence[str],
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[float, bool]:
        """Returns ``(excess_other_taint, provably_team_tainted)`` from public state only."""
        clean_team = [
            (self.seat_ids[int(m)] if str(m).isdigit() else str(m))
            for m in team
        ]
        other_members = [member for member in clean_team if member != str(actor)]
        required = int(
            self.env.num_fails_for_quest[
                min(int(self.env.turn), len(self.env.num_fails_for_quest) - 1)
            ]
        )

        def _pub_prob(entities: Sequence[str], min_count: int) -> float:
            if belief_view is not None:
                return float(
                    belief_view.prob_subset_count(
                        entities, EVIL_LABELS, min_count=min_count, space="public"
                    )
                )
            if self.public_space.conflict_detected:
                return 0.0
            return float(
                self.public_space.prob_subset_count(
                    entities, EVIL_LABELS, min_count=min_count
                )
            )

        provably_tainted = False
        if clean_team:
            try:
                p_team_req = _pub_prob(clean_team, required)
                provably_tainted = p_team_req >= 1.0 - 1e-9
            except (KeyError, ValueError):
                provably_tainted = False

        k_other = len(other_members)
        if k_other <= 0:
            return 0.0, provably_tainted

        num_good = int(self.env.num_good)
        if k_other > num_good:
            prior_other_taint = 1.0
        else:
            prior_other_taint = 1.0 - (
                math.comb(num_good, k_other) / math.comb(self.num_players, k_other)
            )
        try:
            current_other_taint = _pub_prob(other_members, 1)
        except (KeyError, ValueError):
            current_other_taint = prior_other_taint
        excess = max(-1.0, min(1.0, current_other_taint - prior_other_taint))
        if abs(excess) < 1e-6:
            excess = 0.0
        return excess, provably_tainted

    def _action_label_likelihoods(
        self,
        *,
        actor: str,
        team: Sequence[str],
        action_kind: str,
        round_index: int = 0,
        belief_view: BeliefView | None = None,
    ) -> dict[str, float]:
        clean_team = [
            (self.seat_ids[int(m)] if str(m).isdigit() else str(m))
            for m in team
        ]
        self_included = str(actor) in clean_team
        excess_taint, provably_tainted = self._public_team_taint_stats(
            actor, clean_team, belief_view=belief_view
        )
        impossible_clean_for_good = (not self_included) and (
            len(clean_team) > int(self.env.num_good) - 1
        )
        labels, _ = self._labels_and_counts()
        result: dict[str, float] = {}

        if action_kind == "proposal":
            for label in labels:
                if self_included:
                    base = 0.55 if label in EVIL_LABELS else 0.56
                elif impossible_clean_for_good:
                    if label == "Merlin":
                        base = 0.08
                    elif label in EVIL_LABELS:
                        base = 0.48
                    else:
                        base = 0.15
                else:
                    base = 0.45 if label in EVIL_LABELS else 0.44

                if label == "Merlin":
                    val = base - 0.42 * excess_taint
                    if provably_tainted:
                        val = min(val, 0.10)
                elif label in EVIL_LABELS:
                    val = base + 0.25 * excess_taint
                    if provably_tainted:
                        val = max(val, 0.62)
                else:
                    val = base - 0.30 * excess_taint
                    if provably_tainted:
                        val = min(val, 0.18)
                result[label] = max(0.02, min(0.98, val))
            return result

        forced_hammer = int(round_index) >= int(self.env.config.MAX_ROUNDS) - 1
        taint_scale = 0.35 if forced_hammer else 1.0
        eff_taint = excess_taint * taint_scale

        for label in labels:
            if self_included:
                if label == "Merlin":
                    p_app = 0.72 - 0.45 * eff_taint
                    if provably_tainted and not forced_hammer:
                        p_app = min(p_app, 0.18)
                elif label in EVIL_LABELS:
                    p_app = 0.72 + 0.18 * eff_taint
                    if provably_tainted and not forced_hammer:
                        p_app = max(p_app, 0.76)
                else:
                    p_app = 0.72 - 0.32 * eff_taint
                    if provably_tainted and not forced_hammer:
                        p_app = min(p_app, 0.28)
            elif impossible_clean_for_good and not forced_hammer:
                if label == "Merlin":
                    p_app = 0.08 - 0.15 * eff_taint
                elif label in EVIL_LABELS:
                    p_app = 0.68 + 0.18 * eff_taint
                else:
                    p_app = 0.16 - 0.15 * eff_taint
            else:
                if label == "Merlin":
                    p_app = 0.36 - 0.45 * eff_taint
                    if provably_tainted and not forced_hammer:
                        p_app = min(p_app, 0.10)
                elif label in EVIL_LABELS:
                    p_app = 0.46 + 0.32 * eff_taint
                    if provably_tainted and not forced_hammer:
                        p_app = max(p_app, 0.76)
                else:
                    p_app = 0.40 - 0.35 * eff_taint
                    if provably_tainted and not forced_hammer:
                        p_app = min(p_app, 0.16)

            p_app = max(0.02, min(0.98, p_app))
            result[label] = p_app if action_kind == "vote_approve" else (1.0 - p_app)
        return result

    def _conditioned_action_likelihoods(
        self,
        *,
        actor: str,
        team: Sequence[str],
        action_kind: str,
        round_index: int = 0,
        base_likelihoods: Mapping[str, float] | None = None,
        belief_view: BeliefView | None = None,
    ) -> tuple[tuple[str, ...], tuple[str, ...], dict[int, dict[str, float]] | None]:
        """Returns ``(condition_entities, condition_labels, {0: clean, 1: tainted})``.

        Only informed roles (Merlin and informed Evil) shift likelihoods based on the
        latent Evil count among the other team members; uninformed roles keep their
        public-evidence base likelihood identically across counts.
        """
        clean_team = [
            (self.seat_ids[int(m)] if str(m).isdigit() else str(m))
            for m in team
        ]
        condition_entities = tuple(
            member for member in clean_team if member != str(actor)
        )
        condition_labels = tuple(sorted(EVIL_LABELS))
        if not condition_entities:
            return (), condition_labels, None
        self_included = str(actor) in clean_team
        base = (
            dict(base_likelihoods)
            if base_likelihoods is not None
            else self._action_label_likelihoods(
                actor=actor,
                team=clean_team,
                action_kind=action_kind,
                round_index=round_index,
                belief_view=belief_view,
            )
        )
        clean_table = dict(base)
        tainted_table = dict(base)
        forced_hammer = int(round_index) >= int(self.env.config.MAX_ROUNDS) - 1
        labels, _ = self._labels_and_counts()
        informed_evil = EVIL_LABELS - {"Oberon"}
        if action_kind == "proposal":
            for label in labels:
                if label == "Merlin":
                    clean_table[label] = 0.68 if self_included else 0.58
                    tainted_table[label] = 0.18 if self_included else 0.08
                elif label in informed_evil:
                    if self_included:
                        clean_table[label] = 0.58
                        tainted_table[label] = 0.55
                    else:
                        clean_table[label] = 0.22
                        tainted_table[label] = 0.62
        else:
            for label in labels:
                if label == "Merlin":
                    if self_included:
                        p_clean, p_tainted = 0.85, 0.18
                    else:
                        p_clean, p_tainted = 0.78, 0.10
                elif label in informed_evil:
                    if self_included:
                        p_clean, p_tainted = 0.76, 0.78
                    else:
                        p_clean, p_tainted = 0.24, 0.78
                else:
                    continue
                if forced_hammer:
                    p_clean = 0.5 + 0.35 * (p_clean - 0.5)
                    p_tainted = 0.5 + 0.35 * (p_tainted - 0.5)
                p_clean = max(0.02, min(0.98, p_clean))
                p_tainted = max(0.02, min(0.98, p_tainted))
                clean_table[label] = (
                    p_clean if action_kind == "vote_approve" else (1.0 - p_clean)
                )
                tainted_table[label] = (
                    p_tainted if action_kind == "vote_approve" else (1.0 - p_tainted)
                )
        return condition_entities, condition_labels, {0: clean_table, 1: tainted_table}

    def _good_fragile_survival(self) -> FragileRoleSurvivalSpec | None:
        labels, counts = self._labels_and_counts()
        if "Merlin" not in labels or counts.get("Merlin", 0) <= 0:
            return None
        good_successes = self._good_successes()
        if good_successes >= 2:
            weight = 0.85
        elif good_successes == 1:
            weight = 0.35
        else:
            weight = 0.15
        return FragileRoleSurvivalSpec(
            target_labels=("Merlin",),
            weight=weight,
            baseline_utility=0.0,
        )

    def _likelihoods_for_self_inclusion(
        self, *, self_included: bool, action_kind: str
    ) -> dict[str, float]:
        labels, _ = self._labels_and_counts()
        result: dict[str, float] = {}
        for label in labels:
            if action_kind == "proposal":
                base = (0.55 if label in EVIL_LABELS else 0.56) if self_included else 0.44
            elif action_kind == "vote_approve":
                base = 0.72 if self_included else (0.46 if label in EVIL_LABELS else 0.40)
            else:
                base = 0.28 if self_included else (0.54 if label in EVIL_LABELS else 0.60)
            result[label] = max(0.02, min(0.98, base))
        return result

    # -- Outcome branch metadata ---------------------------------------
    def _good_successes(self) -> int:
        return sum(1 for result in self.env.quest_results if bool(result))

    def _failure_count(self) -> int:
        return sum(1 for result in self.env.quest_results if not bool(result))

    @staticmethod
    def _point_leaf(
        value: float,
        *,
        confidence: float = 0.7,
        support: float = 1.0,
        risk: float = 0.0,
        terminal: bool = False,
        domain_features: Mapping[str, float] | None = None,
    ) -> PointLeafSpec:
        return PointLeafSpec(
            value=float(value),
            confidence=float(confidence),
            support=float(support),
            risk=float(risk),
            terminal=bool(terminal),
            domain_features={
                str(key): float(feature)
                for key, feature in dict(domain_features or {}).items()
            },
        )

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

    def _actor_knows_zero_evil(
        self,
        actor: str,
        team: Sequence[str],
        *,
        belief_view: BeliefView | None = None,
    ) -> bool:
        clean_team = [str(member) for member in team]
        if belief_view is not None:
            try:
                prob_zero = float(
                    belief_view.prob_subset_count(
                        clean_team, EVIL_LABELS, max_count=0, space="focal"
                    )
                )
            except (KeyError, ValueError):
                return False
            return prob_zero >= 1.0 - 1e-9
        space = self._focal_spaces.get(str(actor))
        if space is None or space.conflict_detected:
            return False
        try:
            prob_zero = float(
                space.prob_subset_count(clean_team, EVIL_LABELS, max_count=0)
            )
        except (KeyError, ValueError):
            return False
        return prob_zero >= 1.0 - 1e-9

    def _rejection_continuation_value(self, *, team_size: int | None = None) -> float:
        round_index = int(self.env.round)
        k = int(team_size if team_size is not None else self.env.get_team_size())
        size_penalty = 0.14 * max(0, k - 2)
        hammer_penalty = (
            0.05 if round_index >= int(self.env.config.MAX_ROUNDS) - 2 else 0.0
        )
        return max(
            0.16,
            0.58 - size_penalty - 0.08 * float(round_index) - hammer_penalty,
        )

    def _rejection_leaf(self, *, team_size: int | None = None) -> PointLeafSpec:
        rejected_value = self._rejection_continuation_value(team_size=team_size)
        return self._point_leaf(rejected_value, confidence=0.85, risk=0.06)

    def _proposal_approval_probability(self, actor: str, team: Sequence[str]) -> float:
        if int(self.env.round) >= int(self.env.config.MAX_ROUNDS) - 1:
            return 1.0
        return 0.55 if actor in team else 0.45

    def _proposal_commitment_effects(
        self, team: Sequence[str]
    ) -> tuple[CommitmentEffectSpec, ...]:
        clean_team = tuple(str(member) for member in team)
        member_set = set(clean_team)
        effects = [
            CommitmentEffectSpec(
                predicate="include", polarity="include", target_ids=(member,)
            )
            for member in clean_team
        ]
        effects.extend(
            CommitmentEffectSpec(
                predicate="include", polarity="exclude", target_ids=(seat,)
            )
            for seat in self.seat_ids
            if seat not in member_set
        )
        return tuple(effects)

    def _vote_commitment_effects(
        self, team: Sequence[str], *, approved: bool
    ) -> tuple[CommitmentEffectSpec, ...]:
        polarity: Literal["affirm", "deny"] = "affirm" if approved else "deny"
        return tuple(
            CommitmentEffectSpec(
                predicate="support",
                polarity=polarity,
                target_ids=(str(member),),
            )
            for member in team
        )

    def _proposal_branches(
        self,
        *,
        actor: str,
        team: Sequence[str],
        approval_probability: float,
        belief_view: BeliefView | None = None,
    ) -> tuple[OutcomeBranchSpec, ...]:
        good_successes = self._good_successes()
        failures = self._failure_count()
        required_failures = int(
            self.env.num_fails_for_quest[
                min(int(self.env.turn), len(self.env.num_fails_for_quest) - 1)
            ]
        )
        actor_is_good = bool(self.env.is_good[self.seat_index(actor)])
        evil_surrender = (
            not actor_is_good
            and good_successes == 2
            and self._actor_knows_zero_evil(actor, team, belief_view=belief_view)
        )
        sabotage_rate = 0.95 if failures == 2 else (0.80 if actor_is_good else 0.85)
        rejected_leaf = self._rejection_leaf(team_size=len(team))
        approved_probability = max(0.0, min(1.0, float(approval_probability)))
        match_point = 1.0 if (good_successes == 2 or failures == 2) else 0.0
        clean_value = 1.0 if actor_is_good else 0.10
        tainted_value = (
            (0.02 if failures == 2 else 0.10) if actor_is_good else 0.95
        )
        approved_leaf = SubsetThresholdLeafSpec(
            entities=tuple(str(member) for member in team),
            target_labels=tuple(sorted(EVIL_LABELS)),
            threshold_count=required_failures,
            activation_rate=sabotage_rate,
            below_threshold_value=clean_value,
            above_threshold_value=tainted_value,
            risk_scale=0.15,
            support=1.0,
            domain_features={"match_point": match_point},
        )
        fragile_survival = self._good_fragile_survival() if actor_is_good else None
        return (
            OutcomeBranchSpec(
                outcome="approved",
                probability=approved_probability,
                terminal=bool(evil_surrender),
                terminal_utility=-0.05 if evil_surrender else None,
                leaf=approved_leaf,
                fragile_survival=fragile_survival,
            ),
            OutcomeBranchSpec(
                outcome="rejected",
                probability=1.0 - approved_probability,
                terminal=False,
                leaf=rejected_leaf.model_copy(
                    update={"domain_features": {"match_point": match_point}}
                ),
                fragile_survival=fragile_survival,
            ),
        )

    def _vote_branches(
        self,
        *,
        actor: str,
        team: Sequence[str],
        approved_action: bool,
        approval_probability: float,
        belief_view: BeliefView | None = None,
    ) -> tuple[OutcomeBranchSpec, ...]:
        good_successes = self._good_successes()
        failures = self._failure_count()
        required_failures = int(
            self.env.num_fails_for_quest[
                min(int(self.env.turn), len(self.env.num_fails_for_quest) - 1)
            ]
        )
        actor_is_good = bool(self.env.is_good[self.seat_index(actor)])
        evil_surrender = (
            approved_action
            and not actor_is_good
            and good_successes == 2
            and self._actor_knows_zero_evil(actor, team, belief_view=belief_view)
        )
        sabotage_rate = 0.95 if failures == 2 else (0.80 if actor_is_good else 0.85)
        rejected_leaf = self._rejection_leaf(team_size=len(team))
        approved_probability = max(0.0, min(1.0, float(approval_probability)))
        match_point = 1.0 if (good_successes == 2 or failures == 2) else 0.0
        ballot = 1.0 if approved_action else 0.0
        clean_value = 1.0 if actor_is_good else 0.10
        tainted_value = (
            (0.02 if failures == 2 else 0.10) if actor_is_good else 0.95
        )
        approved_leaf = SubsetThresholdLeafSpec(
            entities=tuple(str(member) for member in team),
            target_labels=tuple(sorted(EVIL_LABELS)),
            threshold_count=required_failures,
            activation_rate=sabotage_rate,
            below_threshold_value=clean_value,
            above_threshold_value=tainted_value,
            risk_scale=0.15,
            support=1.0,
            domain_features={"match_point": match_point, "ballot": ballot},
        )
        fragile_survival = self._good_fragile_survival() if actor_is_good else None
        return (
            OutcomeBranchSpec(
                outcome="approved",
                probability=approved_probability,
                terminal=bool(evil_surrender),
                terminal_utility=-0.05 if evil_surrender else None,
                leaf=approved_leaf,
                fragile_survival=fragile_survival,
            ),
            OutcomeBranchSpec(
                outcome="rejected",
                probability=1.0 - approved_probability,
                terminal=False,
                leaf=rejected_leaf.model_copy(
                    update={
                        "domain_features": {
                            "match_point": match_point,
                            "ballot": ballot,
                        }
                    }
                ),
                fragile_survival=fragile_survival,
            ),
        )

    def _quest_branches(
        self,
        *,
        actor: str,
        team: Sequence[str],
        success_action: bool,
        required_failures: int,
    ) -> tuple[OutcomeBranchSpec, ...]:
        good_successes = self._good_successes()
        failures = self._failure_count()
        actor_is_good = bool(self.env.is_good[self.seat_index(actor)])
        needed_other_fails = max(
            0, int(required_failures) - (0 if success_action else 1)
        )
        other_members = [str(member) for member in team if str(member) != str(actor)]
        success_value = 1.0 if actor_is_good else 0.2
        failure_value = 0.2 if actor_is_good else 0.9
        match_point = 1.0 if (good_successes == 2 or failures == 2) else 0.0
        ballot = 1.0 if success_action else 0.0
        if needed_other_fails == 0:
            # Actor's own failure card guarantees quest failure regardless of others.
            return (
                OutcomeBranchSpec(
                    outcome="quest_failure",
                    probability=1.0,
                    terminal=False,
                    leaf=self._point_leaf(
                        failure_value,
                        confidence=1.0,
                        domain_features={
                            "match_point": match_point,
                            "ballot": ballot,
                        },
                    ),
                ),
            )
        return (
            OutcomeBranchSpec(
                outcome="quest_outcome",
                probability=1.0,
                terminal=False,
                leaf=SubsetThresholdLeafSpec(
                    entities=tuple(other_members),
                    target_labels=tuple(sorted(EVIL_LABELS)),
                    threshold_count=needed_other_fails,
                    activation_rate=0.6,
                    below_threshold_value=success_value,
                    above_threshold_value=failure_value,
                    risk_scale=0.15,
                    support=1.0,
                    domain_features={
                        "match_point": match_point,
                        "ballot": ballot,
                    },
                ),
            ),
        )

    def _proposal_candidate(
        self,
        actor: str,
        action_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> ActionCandidate:
        team = tuple(
            self.seat_ids[int(part)]
            for part in action_id.split(":", 1)[1].split(",")
            if part
        )
        round_index = int(stage.domain_context.get("round", self.env.round))
        likelihoods = self._action_label_likelihoods(
            actor=actor,
            team=team,
            action_kind="proposal",
            round_index=round_index,
            belief_view=belief_view,
        )
        cond_entities, cond_labels, cond_table = self._conditioned_action_likelihoods(
            actor=actor,
            team=team,
            action_kind="proposal",
            round_index=round_index,
            base_likelihoods=likelihoods,
            belief_view=belief_view,
        )
        actor_is_good = bool(self.env.is_good[self.seat_index(actor)])
        good_successes = self._good_successes()
        is_catastrophic = (
            not actor_is_good
            and good_successes == 2
            and self._actor_knows_zero_evil(actor, team, belief_view=belief_view)
        )
        domain_ctx = {
            "phase": _PHASE_PROPOSAL,
            "team": list(team),
            "team_size": len(team),
            "quest": int(self.env.turn),
            "round": round_index,
            "actor_in_team": actor in team,
        }
        commitments = self._proposal_commitment_effects(team)
        preview = ActionLikelihoodOp(
            actor_id=actor,
            action=action_id,
            legal_actions=tuple(stage.action_ids),
            public_label_likelihoods=likelihoods,
            condition_entities=cond_entities,
            condition_labels=cond_labels,
            conditioned_label_likelihoods=cond_table,
            exposure_labels=tuple(sorted(EVIL_LABELS | {"Merlin"})),
            domain_context=domain_ctx,
            scope="public",
            commitment_effects=commitments,
        )
        return ActionCandidate(
            action_id=action_id,
            actor_id=actor,
            label="Propose team "
            + ", ".join(seat.replace("seat_", "") for seat in team),
            signaling_preview=preview,
            outcome_branches=self._proposal_branches(
                actor=actor,
                team=team,
                approval_probability=self._proposal_approval_probability(actor, team),
                belief_view=belief_view,
            ),
            catastrophic=bool(is_catastrophic),
            catastrophic_guard=(
                SubsetZeroGuard(
                    entities=tuple(team),
                    target_labels=tuple(sorted(EVIL_LABELS)),
                )
                if not actor_is_good and good_successes == 2
                else None
            ),
            commitment_effects=commitments,
            domain_features=domain_ctx,
        )

    def _team_vote_candidate(
        self,
        actor: str,
        action_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> ActionCandidate:
        team = tuple(str(member) for member in stage.domain_context.get("team", ()))
        approved = action_id == "approve"
        round_index = int(stage.domain_context.get("round", self.env.round))
        likelihoods = self._action_label_likelihoods(
            actor=actor,
            team=team,
            action_kind="vote_approve" if approved else "vote_reject",
            round_index=round_index,
            belief_view=belief_view,
        )
        cond_entities, cond_labels, cond_table = self._conditioned_action_likelihoods(
            actor=actor,
            team=team,
            action_kind="vote_approve" if approved else "vote_reject",
            round_index=round_index,
            base_likelihoods=likelihoods,
            belief_view=belief_view,
        )
        actor_is_good = bool(self.env.is_good[self.seat_index(actor)])
        good_successes = self._good_successes()
        is_catastrophic = (
            approved
            and not actor_is_good
            and good_successes == 2
            and self._actor_knows_zero_evil(actor, team, belief_view=belief_view)
        )
        domain_ctx = {
            "phase": _PHASE_TEAM_VOTE,
            "team": list(team),
            "team_size": len(team),
            "quest": int(self.env.turn),
            "round": round_index,
            "actor_in_team": actor in team,
            "ballot_approve": bool(approved),
            "team_approved": None,
        }
        commitments = self._vote_commitment_effects(team, approved=approved)
        preview = ActionLikelihoodOp(
            actor_id=actor,
            action=action_id,
            legal_actions=("approve", "reject"),
            public_label_likelihoods=likelihoods,
            condition_entities=cond_entities,
            condition_labels=cond_labels,
            conditioned_label_likelihoods=cond_table,
            approval=bool(approved),
            exposure_labels=tuple(sorted(EVIL_LABELS | {"Merlin"})),
            domain_context=domain_ctx,
            scope="public",
            commitment_effects=commitments,
        )
        return ActionCandidate(
            action_id=action_id,
            actor_id=actor,
            label="Approve" if approved else "Reject",
            signaling_preview=preview,
            outcome_branches=self._vote_branches(
                actor=actor,
                team=team,
                approved_action=approved,
                approval_probability=(
                    1.0
                    if round_index >= int(self.env.config.MAX_ROUNDS) - 1
                    else (0.55 if approved else 0.45)
                ),
                belief_view=belief_view,
            ),
            catastrophic=bool(is_catastrophic),
            catastrophic_guard=(
                SubsetZeroGuard(
                    entities=tuple(team),
                    target_labels=tuple(sorted(EVIL_LABELS)),
                )
                if approved and not actor_is_good and good_successes == 2
                else None
            ),
            commitment_effects=commitments,
            domain_features=domain_ctx,
        )

    def _quest_vote_candidate(
        self, actor: str, action_id: str, stage: StageSpec
    ) -> ActionCandidate:
        team = tuple(str(member) for member in stage.domain_context.get("team", ()))
        success = action_id == "pass"
        required_failures = int(
            self.env.num_fails_for_quest[int(self.env.turn)]
        )
        # The public quest roster is the only eligibility fact a plugin may
        # expose.  SymmetryCoordinator intersects it with the acting seat's
        # common-knowledge group, so uninformed seats and Oberon never learn
        # which teammates are secretly evil.
        coordination = (
            QuotaCoordinationSpec(
                coord_kind="quota",
                active_count=required_failures,
                eligible_actors=team,
                active_action="fail",
                passive_action="pass",
            )
            if team
            else None
        )
        domain_ctx = {
            "phase": _PHASE_QUEST_VOTE,
            "team": list(team),
            "team_size": len(team),
            "quest": int(self.env.turn),
            "round": int(self.env.round),
            "required_failures": required_failures,
            "actor_in_team": actor in team,
            "card": 1 if success else 0,
        }
        actor_is_good = bool(self.env.is_good[self.seat_index(actor)])
        informed_evil_on_team = (
            sum(1 for member in team if member in self._informed_evil_members)
            if actor in self._informed_evil_members
            else 0
        )
        # On match point (2 Good successes), playing pass is only catastrophic
        # when the acting Spy cannot rely on strictly more than required_failures
        # coordinated informed-Evil teammates on the quest team.
        evil_pass_catastrophic = (
            not actor_is_good
            and success
            and self._good_successes() == 2
            and informed_evil_on_team <= required_failures
        )
        return ActionCandidate(
            action_id=action_id,
            actor_id=actor,
            label="Success card" if success else "Failure card",
            outcome_branches=self._quest_branches(
                actor=actor,
                team=team,
                success_action=success,
                required_failures=required_failures,
            ),
            catastrophic=bool(
                evil_pass_catastrophic
                or (
                    actor_is_good
                    and not success
                    and self._failure_count() == 2
                )
            ),
            coordination=coordination,
            domain_features=domain_ctx,
        )

    def _assassination_candidate(
        self,
        actor: str,
        action_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> ActionCandidate:
        target = action_id.split(":", 1)[1]
        p_merlin = 0.0
        if belief_view is not None:
            try:
                p_merlin = max(
                    0.0,
                    min(
                        1.0,
                        float(
                            belief_view.prob_subset_count(
                                (target,), ("Merlin",), min_count=1, space="focal"
                            )
                        ),
                    ),
                )
            except (KeyError, ValueError):
                p_merlin = 0.0
        else:
            space = self._focal_spaces.get(str(actor))
            if space is not None and not space.conflict_detected:
                try:
                    p_merlin = max(
                        0.0,
                        min(
                            1.0,
                            float(
                                space.prob_subset_count(
                                    (target,), ("Merlin",), min_count=1
                                )
                            ),
                        ),
                    )
                except (KeyError, ValueError):
                    p_merlin = 0.0
        likelihoods = {
            label: (0.55 if label in EVIL_LABELS else 0.45)
            for label in self._labels_and_counts()[0]
        }
        domain_ctx = {
            "phase": _PHASE_ASSASSINATION,
            "target": target,
            "terminal": True,
        }
        preview = ActionLikelihoodOp(
            actor_id=actor,
            action=action_id,
            legal_actions=tuple(stage.action_ids),
            public_label_likelihoods=likelihoods,
            domain_context=domain_ctx,
            scope="public",
        )
        return ActionCandidate(
            action_id=action_id,
            actor_id=actor,
            label=f"Identify {target}",
            terminal=True,
            catastrophic_guard=SubsetZeroGuard(
                entities=(target,), target_labels=("Merlin",)
            ),
            signaling_preview=preview,
            signaling_target=SubsetProbabilityTarget(
                entities=(target,), target_labels=("Merlin",), min_count=1
            ),
            outcome_branches=(
                OutcomeBranchSpec(
                    outcome="terminal",
                    probability=1.0,
                    terminal=True,
                    terminal_utility=p_merlin,
                    leaf=self._point_leaf(
                        0.0, confidence=0.5, terminal=True
                    ),
                ),
            ),
            domain_features=domain_ctx,
        )

    def legal_actions(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[ActionCandidate, ...]:
        actor = str(actor_id)
        phase = str(stage.domain_context.get("phase", ""))
        if phase == _PHASE_DISCUSSION:
            return (
                ActionCandidate(
                    action_id="speak",
                    actor_id=actor,
                    label="Speak to the table",
                    domain_features={
                        "phase": _PHASE_DISCUSSION,
                        "quest": int(self.env.turn),
                        "round": int(self.env.round),
                    },
                ),
            )
        if phase == _PHASE_PROPOSAL:
            return tuple(
                self._proposal_candidate(actor, action_id, stage, belief_view=belief_view)
                for action_id in self._proposal_ids()
            )
        if phase == _PHASE_TEAM_VOTE:
            return tuple(
                self._team_vote_candidate(actor, action_id, stage, belief_view=belief_view)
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
                self._assassination_candidate(
                    actor, action_id, stage, belief_view=belief_view
                )
                for action_id in stage.action_ids
            )
        return ()

    def _build_relational_claim(
        self,
        *,
        speaker_id: str,
        target_id: str,
        claim_kind: Literal["accuse", "vouch", "include", "exclude"],
        polarity: Literal["affirm", "deny", "include", "exclude"],
    ) -> RelationalClaimOp:
        """Constructs a mild, role-symmetric RelationalClaimOp (zero hidden state)."""
        labels, _counts = self._labels_and_counts()
        is_hostile = claim_kind in {"accuse", "exclude"}
        target_labels = tuple(sorted(EVIL_LABELS if is_hostile else GOOD_LABELS))
        # Preview likelihood ratios (1.25 : 0.80 for Merlin, 0.85 : 1.15 for Evil)
        # preserve full speaker-side exposure sensitivity, while conservative online
        # ratios (1.10 : 0.91 for Merlin, 0.92 : 1.08 for Evil) prevent cheap-talk
        # utterances from overriding world-conditioned voting posteriors.
        informed: dict[str, tuple[float, float]] = {}
        online_informed: dict[str, tuple[float, float]] = {}
        uninformed: list[str] = []
        for label in labels:
            if label == "Merlin":
                informed[label] = (1.25, 0.80)
                online_informed[label] = (1.10, 0.91)
            elif label in EVIL_LABELS:
                informed[label] = (0.85, 1.15)
                online_informed[label] = (0.92, 1.08)
            else:
                uninformed.append(label)
        return RelationalClaimOp(
            speaker_id=str(speaker_id),
            target_id=str(target_id),
            claim_kind=claim_kind,
            polarity=polarity,
            target_labels=target_labels,
            informed_likelihoods=informed,
            online_informed_likelihoods=online_informed,
            uninformed_speaker_labels=tuple(sorted(uninformed)),
            scope="public",
        )

    def _extract_discussion_claims(
        self, speaker_id: str, public_text: str
    ) -> tuple[RelationalClaimOp, ...]:
        """Extracts RelationalClaimOps strictly from sanitized public speech text."""
        clean = str(public_text or "").strip()
        if not clean:
            return ()
        normalized = re.sub(
            rf"\b(?:seat|player)\s+([0-{max(0, self.num_players - 1)}])\b",
            r"seat_\1",
            clean,
            flags=re.I,
        )
        stances = extract_relational_stances(
            normalized,
            actor_id=str(speaker_id),
            entities=self.seat_ids,
        )
        ops: list[RelationalClaimOp] = []
        for claim_kind, polarity, target_id in stances:
            if claim_kind not in {"accuse", "vouch", "include", "exclude"}:
                continue
            if polarity not in {"affirm", "deny", "include", "exclude"}:
                continue
            ops.append(
                self._build_relational_claim(
                    speaker_id=str(speaker_id),
                    target_id=str(target_id),
                    claim_kind=claim_kind,  # type: ignore[arg-type]
                    polarity=polarity,  # type: ignore[arg-type]
                )
            )
        return tuple(ops)

    def preview_speech_ops(
        self,
        actor_id: str,
        stage: StageSpec,
        draft_text: str,
    ) -> tuple[RelationalClaimOp, ...]:
        """Translates a candidate discussion draft into standard RelationalClaimOps."""
        if stage.domain_context.get("phase") != _PHASE_DISCUSSION:
            return ()
        team_size = stage.domain_context.get("team_size")
        sanitizer = AvalonDraftSanitizer(
            self.num_players,
            None if team_size is None else int(team_size),
        )
        public_text = sanitizer.sanitize_unconditional(draft_text)
        return self._extract_discussion_claims(str(actor_id), public_text)

    def communication_goals(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[GoalOption, ...]:
        """Synthesizes typed rhetorical GoalOptions for Avalon discussion turns."""
        if stage.channel is None and stage.modality not in {"communication", "joint"}:
            return ()
        actor = str(actor_id)
        marginals = belief_view.marginals("focal") if belief_view is not None else {}
        public_marginals = (
            belief_view.marginals("public") if belief_view is not None else {}
        )
        others = [seat for seat in self.seat_ids if seat != actor]
        _labels, counts = self._labels_and_counts()

        def _p_evil(marg: Mapping[str, Mapping[str, float]], seat: str) -> float:
            return sum(float(marg.get(seat, {}).get(role, 0.0)) for role in EVIL_LABELS)

        def _p_good(marg: Mapping[str, Mapping[str, float]], seat: str) -> float:
            return sum(float(marg.get(seat, {}).get(role, 0.0)) for role in GOOD_LABELS)

        actor_knows_self_evil = _p_evil(marginals, actor) >= 1.0 - 1e-9
        goals: list[GoalOption] = []
        suspect: str | None = None
        ally: str | None = None
        suspect_plaus = 0.5
        ally_plaus = 0.5

        if actor_knows_self_evil:
            fragile: tuple[str, ...] = tuple(sorted(EVIL_LABELS))
            known_evil_partners = [
                seat for seat in others if _p_evil(marginals, seat) >= 1.0 - 1e-9
            ]
            non_spy_candidates = [
                seat for seat in others if seat not in known_evil_partners
            ]
            accuse_pool = non_spy_candidates if non_spy_candidates else others
            if accuse_pool:
                suspect = sorted(
                    accuse_pool,
                    key=lambda s: (-_p_evil(public_marginals, s), s),
                )[0]
                suspect_plaus = max(
                    0.15, min(0.95, 0.4 + 0.5 * _p_evil(public_marginals, suspect))
                )
            if len(others) >= 2:
                unburned_partners = [
                    seat
                    for seat in known_evil_partners
                    if seat != suspect and _p_good(public_marginals, seat) >= 0.55
                ]
                if unburned_partners:
                    vouch_pool = unburned_partners
                else:
                    good_pool = [seat for seat in non_spy_candidates if seat != suspect]
                    vouch_pool = (
                        good_pool if good_pool else [s for s in others if s != suspect]
                    )
                if vouch_pool:
                    ally = sorted(
                        vouch_pool,
                        key=lambda s: (-_p_good(public_marginals, s), s),
                    )[0]
                    ally_plaus = max(
                        0.15, min(0.95, 0.35 + 0.55 * _p_good(public_marginals, ally))
                    )
        else:
            fragile = ("Merlin",) if counts.get("Merlin", 0) > 0 else ()
            ranked_evil = sorted(
                others,
                key=lambda s: _p_evil(marginals, s),
                reverse=True,
            )
            if ranked_evil:
                suspect = ranked_evil[0]
                suspect_plaus = max(
                    0.15, min(0.95, 0.4 + 0.5 * _p_evil(marginals, suspect))
                )
            if len(ranked_evil) >= 2:
                ally = ranked_evil[-1]
                ally_plaus = max(
                    0.15, min(0.95, 0.35 + 0.55 * _p_good(marginals, ally))
                )

        if suspect is not None:
            goals.append(
                GoalOption(
                    goal_id=f"accuse_{suspect}",
                    description=f"Raise public scrutiny of {suspect} based on quest and voting record.",
                    public_plausibility=suspect_plaus,
                    focal_utility=0.75,
                    evidence_entities=(suspect,),
                    target_labels=tuple(sorted(EVIL_LABELS)),
                    implied_claims=(
                        self._build_relational_claim(
                            speaker_id=actor,
                            target_id=suspect,
                            claim_kind="accuse",
                            polarity="deny",
                        ),
                    ),
                    fragile_labels=fragile,
                )
            )
        if ally is not None:
            goals.append(
                GoalOption(
                    goal_id=f"vouch_{ally}",
                    description=f"Build consensus supporting {ally} as a reliable teammate.",
                    public_plausibility=ally_plaus,
                    focal_utility=0.65,
                    evidence_entities=(ally,),
                    target_labels=tuple(sorted(GOOD_LABELS)),
                    implied_claims=(
                        self._build_relational_claim(
                            speaker_id=actor,
                            target_id=ally,
                            claim_kind="vouch",
                            polarity="affirm",
                        ),
                    ),
                    fragile_labels=fragile,
                )
            )
        goals.append(
            GoalOption(
                goal_id="coordinate_team_evidence",
                description="Anchor the proposed team selection to public quest outcomes and vote patterns.",
                public_plausibility=0.80,
                focal_utility=0.50,
                implied_claims=(),
                fragile_labels=fragile,
            )
        )
        return tuple(goals)

    # -- Apply / transitions -------------------------------------------
    def _record_counter(self, seat: str, key: str, amount: int = 1) -> None:
        self._metrics[seat]["counters"][key] += int(amount)

    def _speech_event(
        self,
        decision: TurnDecision,
        step: int,
        *,
        text_override: str | None = None,
        epistemic_ops: tuple[RelationalClaimOp, ...] = (),
    ) -> ObservationEvent:
        actor = str(decision.actor_id)
        if text_override is not None:
            text = str(text_override)
        elif decision.utterance is not None:
            text = str(decision.utterance.text or "")
        else:
            text = ""
        digest = hashlib.sha1(f"{step}:{actor}:{text}".encode()).hexdigest()[:12]
        return ObservationEvent(
            event_id=f"speech_{step}_{digest}",
            step=step,
            kind="public_speech",
            actor_id=actor,
            summary=text or f"{actor} chooses not to add a statement.",
            scope="public",
            channel_id="discussion",
            utterance_text=text,
            epistemic_ops=epistemic_ops,
            metadata={
                "speaker": actor,
                "speech": text,
                "step": step,
                "channel_id": "discussion",
            },
        )

    def _apply_discussion(
        self, decisions: Sequence[TurnDecision], stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        events: list[ObservationEvent] = []
        team_size = stage.domain_context.get("team_size")
        sanitizer = AvalonDraftSanitizer(
            self.num_players,
            None if team_size is None else int(team_size),
        )
        for decision in decisions:
            actor = str(decision.actor_id)
            raw_text = (
                str(decision.utterance.text or "")
                if decision.utterance is not None
                else ""
            )
            public_text = sanitizer.sanitize_unconditional(raw_text)
            claim_ops = self._extract_discussion_claims(actor, public_text)
            events.append(
                self._speech_event(
                    decision,
                    step,
                    text_override=public_text,
                    epistemic_ops=claim_ops,
                )
            )
            self._record_counter(actor, "speech_actions")
        if not self._discussion_queue:
            self._discussion_done_token = self._discussion_token()
        _ = stage
        return events

    def _parse_team(self, decision: TurnDecision) -> tuple[str, ...]:
        metadata_team = decision.metadata.get("team")
        if isinstance(metadata_team, Sequence) and not isinstance(
            metadata_team, (str, bytes)
        ):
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
        quest = int(stage.domain_context.get("quest", self.env.turn))
        if actor not in team:
            self._record_counter(actor, "self_excluding_proposals")
        self._record_counter(actor, "proposals")
        team_numbers = sorted(int(member) for member in indices)
        round_index = int(stage.domain_context.get("round", self.env.round))
        proposal_likelihoods = self._action_label_likelihoods(
            actor=actor,
            team=team,
            action_kind="proposal",
            round_index=round_index,
        )
        prop_cond_entities, prop_cond_labels, prop_cond_table = (
            self._conditioned_action_likelihoods(
                actor=actor,
                team=team,
                action_kind="proposal",
                round_index=round_index,
                base_likelihoods=proposal_likelihoods,
            )
        )
        proposal_op = ActionLikelihoodOp(
            actor_id=actor,
            action=str(decision.action_id or ""),
            legal_actions=tuple(stage.action_ids),
            public_label_likelihoods=proposal_likelihoods,
            condition_entities=prop_cond_entities,
            condition_labels=prop_cond_labels,
            conditioned_label_likelihoods=prop_cond_table,
            domain_context={
                "phase": _PHASE_PROPOSAL,
                "team": list(team),
                "team_size": len(team),
                "quest": quest,
                "round": round_index,
                "actor_in_team": actor in team,
            },
            scope="public",
            commitment_effects=self._proposal_commitment_effects(team),
        )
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
                epistemic_ops=(proposal_op,),
                metadata={
                    "leader": actor,
                    "team": list(team),
                    "team_numbers": team_numbers,
                    "quest": quest,
                    "round": round_index,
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
        team = tuple(str(member) for member in stage.domain_context.get("team", ()))
        round_index = int(stage.domain_context.get("round", 0))
        quest = int(stage.domain_context.get("quest", 0))
        action_observations_list: list[ActionLikelihoodOp] = []
        for seat in self.seat_ids:
            vote_kind = "vote_approve" if ballots[seat] else "vote_reject"
            vote_likelihoods = self._action_label_likelihoods(
                actor=seat,
                team=team,
                action_kind=vote_kind,
                round_index=round_index,
            )
            v_cond_entities, v_cond_labels, v_cond_table = (
                self._conditioned_action_likelihoods(
                    actor=seat,
                    team=team,
                    action_kind=vote_kind,
                    round_index=round_index,
                    base_likelihoods=vote_likelihoods,
                )
            )
            action_observations_list.append(
                ActionLikelihoodOp(
                    actor_id=seat,
                    action="approve" if ballots[seat] else "reject",
                    legal_actions=("approve", "reject"),
                    public_label_likelihoods=vote_likelihoods,
                    condition_entities=v_cond_entities,
                    condition_labels=v_cond_labels,
                    conditioned_label_likelihoods=v_cond_table,
                    approval=bool(ballots[seat]),
                    domain_context={
                        "phase": _PHASE_TEAM_VOTE,
                        "team": list(team),
                        "team_size": len(team),
                        "quest": quest,
                        "round": round_index,
                        "ballot_approve": bool(ballots[seat]),
                        "team_approved": bool(approved),
                        "actor_in_team": seat in team,
                    },
                    scope="public",
                    commitment_effects=self._vote_commitment_effects(
                        team, approved=bool(ballots[seat])
                    ),
                )
            )
        action_observations = tuple(action_observations_list)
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
                epistemic_ops=action_observations,
                metadata={
                    "ballots": ballots,
                    "approved": bool(approved),
                    "team": list(team),
                    "quest": quest,
                    "round": round_index,
                },
            )
        ]

    def _apply_quest_vote(
        self, decisions: Sequence[TurnDecision], stage: StageSpec, step: int
    ) -> list[ObservationEvent]:
        team = tuple(str(member) for member in stage.domain_context.get("team", ()))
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
        quest_before = int(stage.domain_context.get("quest", self.env.turn))
        required = int(
            stage.domain_context.get(
                "required_failures",
                self.env.num_fails_for_quest[
                    min(
                        quest_before,
                        len(self.env.num_fails_for_quest) - 1,
                    )
                ],
            )
        )
        _phase, _done, success, num_fails = self.env.gather_quest_votes(votes)
        if required == 1 and int(num_fails) >= 2:
            for seat, card in zip(team, votes, strict=True):
                if card == 0:
                    self._record_counter(seat, "double_fail_quests")
        self._record_public_task_constraint(team, int(num_fails))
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
                epistemic_ops=(
                    SubsetConstraintOp(
                        entities=tuple(team),
                        target_labels=tuple(sorted(EVIL_LABELS)),
                        min_count=int(num_fails),
                        reason="Anonymous public task outcome.",
                    ),
                    SubsetCountLikelihoodOp(
                        entities=tuple(team),
                        target_labels=tuple(sorted(EVIL_LABELS)),
                        observed_count=int(num_fails),
                        event_rate=0.75,
                    ),
                ),
                metadata={
                    "quest": quest_before,
                    "team": list(team),
                    "num_fails": int(num_fails),
                    "success": bool(success),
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
                metadata={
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
        step = int(stage.step)
        actor_set = set(stage.actor_ids)
        actual = {str(decision.actor_id) for decision in decisions}
        if actual != actor_set:
            raise ValueError(
                f"stage {stage.stage_id!r} expected decisions from {sorted(actor_set)}, "
                f"got {sorted(actual)}"
            )
        phase = str(stage.domain_context.get("phase", ""))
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

    # -- Seat-scoped outcome -------------------------------------------
    def seat_outcomes(self) -> Mapping[str, SeatOutcome]:
        topology = self.topology()
        winner = self.winner_faction()
        outcomes: dict[str, SeatOutcome] = {}
        for seat in self.seat_ids:
            state = self._metrics[seat]
            faction = topology.faction_of(seat)
            wins = losses = draws = 0
            raw_utility = 0.0
            if winner is not None:
                if faction == winner:
                    wins = 1
                    raw_utility = 1.0
                else:
                    losses = 1
            outcomes[seat] = SeatOutcome(
                seat_id=seat,
                faction_id=faction,
                role_label=str(state["role_label"]),
                raw_utility=float(raw_utility),
                normalized_utility=topology.normalize_utility(raw_utility),
                games=1,
                wins=wins,
                losses=losses,
                draws=draws,
                counters={
                    str(key): int(value)
                    for key, value in dict(state["counters"]).items()
                },
                sums={
                    str(key): float(value)
                    for key, value in dict(state["sums"]).items()
                },
                brier_count=int(state["brier_count"]),
                brier_sum=float(state["brier_sum"]),
            )
        return outcomes

    # -- Deterministic role queries for evaluation ----------------------

__all__ = [
    "AvalonEnvPlugin",
    "EVIL_LABELS",
    "GOOD_LABELS",
    "ROLE_ORDER",
]
