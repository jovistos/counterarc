"""Avalon ``EpisodeEnv`` implementation: stages, transitions, and public stimuli.

Delegates night-vision / role ConstraintSpace construction and action
likelihoods to :mod:`.epistemics`, and ActionCandidate / GoalOption builders
to :mod:`.appraisal`.
"""

from __future__ import annotations

import hashlib
import itertools
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from canonarc.tom import ConstraintSpace

from counterarc.core.channels import ChannelSpec, SeatOutcome, StageSpec, TurnDecision
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    ActionLikelihoodOp,
    BeliefView,
    EpistemicSeed,
    GoalOption,
    GroupSpaceSpec,
    ObservationEvent,
    OutcomeBranchSpec,
    RelationalClaimOp,
    SubsetConstraintOp,
    SubsetCountLikelihoodOp,
)
from counterarc.core.topology import GameTopology

from .appraisal import (
    PHASE_ASSASSINATION,
    PHASE_DISCUSSION,
    PHASE_PROPOSAL,
    PHASE_QUEST_VOTE,
    PHASE_TEAM_VOTE,
    assassination_candidate,
    build_communication_goals,
    failure_count,
    good_successes,
    proposal_branches,
    proposal_candidate,
    proposal_commitment_effects,
    quest_vote_candidate,
    team_vote_candidate,
    vote_branches,
    vote_commitment_effects,
)
from .engine import AvalonGameEnvironment
from .epistemics import (
    EVIL_LABELS,
    GOOD_LABELS,
    ROLE_ORDER,
    action_label_likelihoods,
    build_belief_spaces,
    build_group_space_specs,
    build_night_observations,
    build_relational_claim,
    conditioned_action_likelihoods,
    extract_discussion_claims,
    labels_and_counts,
)
from .presets import generate_presets
from .sanitizer import FACT_PREDICATES, AvalonDraftSanitizer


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
        """Side labels (``good``/``evil``) used in domain annotations."""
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
        self._night_events = build_night_observations(
            self.seat_ids, self.seat_roles(), self.seat_sides()
        )

    def initial_observations(self) -> tuple[ObservationEvent, ...]:
        return self._night_events

    def _seed_belief_spaces(self) -> None:
        (
            self.public_space,
            self._focal_spaces,
            self._informed_evil_members,
            self._informed_evil_group_space,
        ) = build_belief_spaces(
            self.env, self.seat_ids, self.seat_roles(), self.seat_sides()
        )

    def group_space_specs(self, seat_id: str) -> tuple[GroupSpaceSpec, ...]:
        """Returns typed auxiliary group belief spaces for ``seat_id``."""
        return build_group_space_specs(
            self.env,
            self.seat_ids,
            seat_id,
            self._focal_spaces,
            self._informed_evil_members,
            self._informed_evil_group_space,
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

    # -- Stage construction with public stimuli -------------------------
    def _next_stage_step(self) -> int:
        step = self._next_step
        self._next_step += 1
        return step

    def _discussion_token(self) -> tuple[int, int]:
        return (int(self.env.round), int(self.env.turn))

    def _required_failures(self, quest_index: int | None = None) -> int:
        idx = int(self.env.turn if quest_index is None else quest_index)
        clamped = min(max(0, idx), len(self.env.num_fails_for_quest) - 1)
        return int(self.env.num_fails_for_quest[clamped])

    def _score_summary(self) -> str:
        return f"{good_successes(self.env)} Good - {failure_count(self.env)} Evil"

    def _build_discussion_stage(
        self, step: int, seat: str, token: tuple[int, int]
    ) -> StageSpec:
        quest = int(self.env.turn)
        round_index = int(self.env.round)
        max_rounds = int(self.env.config.MAX_ROUNDS)
        team_size = int(self.env.get_team_size())
        required_fails = self._required_failures(quest)
        leader = self.seat_ids[int(self.env.get_quest_leader())]
        stimulus = (
            f"Discussion before Quest {quest + 1} (attempt {round_index + 1}/{max_rounds}, "
            f"team size {team_size}, required failures {required_fails}, leader {leader}; "
            f"score: {self._score_summary()}). "
            "Share a concise public statement based on the public record without revealing hidden roles."
        )
        return StageSpec(
            stage_id=f"discussion_r{round_index}_q{quest}_{seat}_s{step}",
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
            stimulus=stimulus,
            terminal=False,
            calibration_timing="none",
            domain_context={
                "phase": PHASE_DISCUSSION,
                "quest": quest,
                "round": round_index,
                "team_size": team_size,
                "speech": True,
                "discussion_token": token,
            },
        )

    def _build_proposal_stage(self, step: int) -> StageSpec:
        quest = int(self.env.turn)
        round_index = int(self.env.round)
        max_rounds = int(self.env.config.MAX_ROUNDS)
        team_size = int(self.env.get_team_size())
        required_fails = self._required_failures(quest)
        leader = self.seat_ids[int(self.env.get_quest_leader())]
        action_ids = tuple(self._proposal_ids())
        stimulus = (
            f"Team Proposal for Quest {quest + 1} (attempt {round_index + 1}/{max_rounds}, "
            f"team size {team_size}, required failures {required_fails}; "
            f"score: {self._score_summary()}). "
            f"As leader ({leader}), propose a team of {team_size} seats by choosing a legal action_id."
        )
        return StageSpec(
            stage_id=f"proposal_r{round_index}_q{quest}_s{step}",
            step=step,
            kind="sequential",
            modality="action",
            actor_ids=(leader,),
            action_ids=action_ids,
            stimulus=stimulus,
            terminal=False,
            calibration_timing="none",
            domain_context={
                "phase": PHASE_PROPOSAL,
                "quest": quest,
                "round": round_index,
                "team_size": team_size,
                "leader": leader,
            },
        )

    def _build_team_vote_stage(self, step: int) -> StageSpec:
        quest = int(self.env.turn)
        round_index = int(self.env.round)
        max_rounds = int(self.env.config.MAX_ROUNDS)
        required_fails = self._required_failures(quest)
        team = tuple(
            self.seat_ids[int(member)]
            for member in sorted(self.env.get_current_quest_team())
        )
        stimulus = (
            f"Team Vote for Quest {quest + 1} (attempt {round_index + 1}/{max_rounds}, "
            f"proposed team: {', '.join(team)}, required failures {required_fails}; "
            f"score: {self._score_summary()}). "
            "Vote 'approve' to send this team or 'reject' to advance leadership."
        )
        return StageSpec(
            stage_id=f"team_vote_r{round_index}_q{quest}_s{step}",
            step=step,
            kind="simultaneous",
            modality="action",
            actor_ids=self.seat_ids,
            action_ids=("approve", "reject"),
            stimulus=stimulus,
            terminal=False,
            calibration_timing="none",
            domain_context={
                "phase": PHASE_TEAM_VOTE,
                "quest": quest,
                "round": round_index,
                "team": team,
                "team_size": len(team),
            },
        )

    def _build_quest_vote_stage(self, step: int) -> StageSpec:
        quest = int(self.env.turn)
        round_index = int(self.env.round)
        required_fails = self._required_failures(quest)
        team = tuple(
            self.seat_ids[int(member)]
            for member in sorted(self.env.get_current_quest_team())
        )
        stimulus = (
            f"Quest Card for Quest {quest + 1} (team: {', '.join(team)}, "
            f"required failures {required_fails}; score: {self._score_summary()}). "
            "Choose a legal quest card ('pass' or 'fail' if allowed by your side)."
        )
        return StageSpec(
            stage_id=f"quest_vote_q{quest}_r{round_index}_s{step}",
            step=step,
            kind="simultaneous",
            modality="action",
            actor_ids=team,
            action_ids=("pass", "fail"),
            stimulus=stimulus,
            terminal=False,
            calibration_timing="post_observe",
            domain_context={
                "phase": PHASE_QUEST_VOTE,
                "quest": quest,
                "round": round_index,
                "team": team,
                "team_size": len(team),
                "required_failures": required_fails,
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
        stimulus = (
            f"Assassination phase (score: {self._score_summary()}). "
            f"As Assassin ({assassin}), identify Merlin by choosing a legal target action_id."
        )
        return StageSpec(
            stage_id=f"assassination_s{step}",
            step=step,
            kind="sequential",
            modality="action",
            actor_ids=(assassin,),
            action_ids=action_ids,
            stimulus=stimulus,
            terminal=False,
            calibration_timing="none",
            domain_context={
                "phase": PHASE_ASSASSINATION,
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
                self._stage = self._build_discussion_stage(step, seat, token)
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
        return [
            "propose:" + ",".join(str(member) for member in combo)
            for combo in combos
        ]

    def sanitizer_for(self, actor_id: str, stage: StageSpec) -> AvalonDraftSanitizer:
        _ = actor_id
        team_size = stage.domain_context.get("team_size")
        return AvalonDraftSanitizer(
            num_players=self.num_players,
            team_size=None if team_size is None else int(team_size),
        )

    # -- Delegated appraisal & claim helpers ----------------------------
    def _proposal_branches(
        self,
        *,
        actor: str,
        team: Sequence[str],
        approval_probability: float,
        belief_view: BeliefView | None = None,
    ) -> tuple[OutcomeBranchSpec, ...]:
        return proposal_branches(
            self.env,
            self.seat_ids,
            self._focal_spaces,
            actor=actor,
            team=team,
            approval_probability=approval_probability,
            belief_view=belief_view,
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
        return vote_branches(
            self.env,
            self.seat_ids,
            self._focal_spaces,
            actor=actor,
            team=team,
            approved_action=approved_action,
            approval_probability=approval_probability,
            belief_view=belief_view,
        )

    def _build_relational_claim(
        self,
        *,
        speaker_id: str,
        target_id: str,
        claim_kind: Literal["accuse", "vouch", "include", "exclude"],
        polarity: Literal["affirm", "deny", "include", "exclude"],
    ) -> RelationalClaimOp:
        labels, _counts = labels_and_counts(self.env)
        return build_relational_claim(
            labels,
            speaker_id=speaker_id,
            target_id=target_id,
            claim_kind=claim_kind,
            polarity=polarity,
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
        if phase == PHASE_DISCUSSION:
            return (
                ActionCandidate(
                    action_id="speak",
                    actor_id=actor,
                    label="Speak to the table",
                    domain_features={
                        "phase": PHASE_DISCUSSION,
                        "quest": int(self.env.turn),
                        "round": int(self.env.round),
                    },
                ),
            )
        if phase == PHASE_PROPOSAL:
            return tuple(
                proposal_candidate(
                    self.env,
                    self.seat_ids,
                    self.public_space,
                    self._focal_spaces,
                    actor,
                    action_id,
                    stage,
                    belief_view=belief_view,
                )
                for action_id in self._proposal_ids()
            )
        if phase == PHASE_TEAM_VOTE:
            return tuple(
                team_vote_candidate(
                    self.env,
                    self.seat_ids,
                    self.public_space,
                    self._focal_spaces,
                    actor,
                    action_id,
                    stage,
                    belief_view=belief_view,
                )
                for action_id in ("approve", "reject")
            )
        if phase == PHASE_QUEST_VOTE:
            is_good = bool(self.env.is_good[self.seat_index(actor)])
            quest_actions = ("pass",) if is_good else ("pass", "fail")
            return tuple(
                quest_vote_candidate(
                    self.env,
                    self.seat_ids,
                    self._informed_evil_members,
                    actor,
                    action_id,
                    stage,
                )
                for action_id in quest_actions
            )
        if phase == PHASE_ASSASSINATION:
            return tuple(
                assassination_candidate(
                    self.env,
                    self._focal_spaces,
                    actor,
                    action_id,
                    stage,
                    belief_view=belief_view,
                )
                for action_id in stage.action_ids
            )
        return ()

    def preview_speech_ops(
        self,
        actor_id: str,
        stage: StageSpec,
        draft_text: str,
    ) -> tuple[RelationalClaimOp, ...]:
        """Translates a candidate discussion draft into standard RelationalClaimOps."""
        if stage.domain_context.get("phase") != PHASE_DISCUSSION:
            return ()
        team_size = stage.domain_context.get("team_size")
        sanitizer = AvalonDraftSanitizer(
            self.num_players,
            None if team_size is None else int(team_size),
        )
        public_text = sanitizer.sanitize_unconditional(draft_text)
        labels, _counts = labels_and_counts(self.env)
        return extract_discussion_claims(
            labels, self.seat_ids, str(actor_id), public_text
        )

    def communication_goals(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[GoalOption, ...]:
        """Synthesizes typed rhetorical GoalOptions for Avalon discussion turns."""
        return build_communication_goals(
            self.env,
            self.seat_ids,
            actor_id,
            stage,
            belief_view=belief_view,
        )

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
        labels, _counts = labels_and_counts(self.env)
        for decision in decisions:
            actor = str(decision.actor_id)
            raw_text = (
                str(decision.utterance.text or "")
                if decision.utterance is not None
                else ""
            )
            public_text = sanitizer.sanitize_unconditional(raw_text)
            claim_ops = extract_discussion_claims(
                labels, self.seat_ids, actor, public_text
            )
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
        proposal_likelihoods = action_label_likelihoods(
            self.env,
            self.seat_ids,
            self.public_space,
            actor=actor,
            team=team,
            action_kind="proposal",
            round_index=round_index,
        )
        prop_cond_entities, prop_cond_labels, prop_cond_table = (
            conditioned_action_likelihoods(
                self.env,
                self.seat_ids,
                self.public_space,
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
                "phase": PHASE_PROPOSAL,
                "team": list(team),
                "team_size": len(team),
                "quest": quest,
                "round": round_index,
                "actor_in_team": actor in team,
            },
            scope="public",
            commitment_effects=proposal_commitment_effects(self.seat_ids, team),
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
                raise ValueError(
                    f"invalid public ballot {decision.action_id!r} from {seat}"
                )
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
            vote_likelihoods = action_label_likelihoods(
                self.env,
                self.seat_ids,
                self.public_space,
                actor=seat,
                team=team,
                action_kind=vote_kind,
                round_index=round_index,
            )
            v_cond_entities, v_cond_labels, v_cond_table = (
                conditioned_action_likelihoods(
                    self.env,
                    self.seat_ids,
                    self.public_space,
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
                        "phase": PHASE_TEAM_VOTE,
                        "team": list(team),
                        "team_size": len(team),
                        "quest": quest,
                        "round": round_index,
                        "ballot_approve": bool(ballots[seat]),
                        "team_approved": bool(approved),
                        "actor_in_team": seat in team,
                    },
                    scope="public",
                    commitment_effects=vote_commitment_effects(
                        team, approved=bool(ballots[seat])
                    ),
                )
            )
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
                epistemic_ops=tuple(action_observations_list),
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
                raise ValueError(
                    f"invalid task card {decision.action_id!r} from {seat}"
                )
            if (
                bool(self.env.is_good[self.seat_index(seat)])
                and decision.action_id != "pass"
            ):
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
                self._required_failures(quest_before),
            )
        )
        _phase, _done, success, num_fails = self.env.gather_quest_votes(votes)
        if required == 1 and int(num_fails) >= 2:
            for seat, card in zip(team, votes, strict=True):
                if card == 0:
                    self._record_counter(seat, "double_fail_quests")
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
        if phase == PHASE_DISCUSSION:
            events = self._apply_discussion(decisions, stage, step)
        elif phase == PHASE_PROPOSAL:
            events = self._apply_proposal(decisions, stage, step)
        elif phase == PHASE_TEAM_VOTE:
            events = self._apply_team_vote(decisions, stage, step)
        elif phase == PHASE_QUEST_VOTE:
            events = self._apply_quest_vote(decisions, stage, step)
        elif phase == PHASE_ASSASSINATION:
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


__all__ = [
    "AvalonEnvPlugin",
    "EVIL_LABELS",
    "GOOD_LABELS",
    "ROLE_ORDER",
]
