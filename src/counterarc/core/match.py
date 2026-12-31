"""Domain-general turn-and-observation match driver.

:class:`MatchDriver` owns the step loop between an :class:`EpisodeEnv` and its
seat participants, reusing a single match-scoped ``ThreadPoolExecutor`` across
simultaneous stages and attaching typed ``EpisodeCognitiveTrace`` and
``AgentTelemetry`` snapshots via explicit protocol methods.  Visibility is
decided exclusively by the universal scope fields on ``ObservationEvent``.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .calibration import CalibrationEvaluator, CalibrationPoint, GroundTruthTarget
from .channels import SeatOutcome, StageSpec, TurnDecision
from .epistemic_ir import (
    ActionCandidate,
    BeliefUpdateOp,
    HindsightTarget,
    ObservationEvent,
)
from .ports import (
    ActorStimulusEnv,
    CoarseLabelEnv,
    EpisodeEnv,
    EpistemicParticipant,
    HindsightEvaluatorEnv,
    SpeechPreviewEnv,
    TurnContext,
)
from .telemetry import AgentTelemetry
from .topology import SeatId
from .trace import EpisodeCognitiveTrace


class MatchRecord(BaseModel):
    """Immutable result of one driven match with all seat-scoped diagnostics preserved."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    seat_outcomes: dict[SeatId, SeatOutcome]
    stage_count: int = 0
    steps_completed: int = 0
    transcript: tuple[str, ...] = ()
    public_events: tuple[str, ...] = ()
    utterances_by_seat: dict[SeatId, tuple[str, ...]] = Field(default_factory=dict)
    public_utterances_by_seat: dict[SeatId, tuple[str, ...]] = Field(default_factory=dict)
    group_utterances_by_seat: dict[SeatId, tuple[str, ...]] = Field(default_factory=dict)
    communication_stages_seen: int = 0
    termination_reason: str = "terminated"
    worlds: dict[str, Any] = Field(default_factory=dict)
    cognitive_traces: dict[str, Any] = Field(default_factory=dict)
    telemetry_by_seat: dict[SeatId, AgentTelemetry] = Field(default_factory=dict)
    calibration_points_by_seat: dict[SeatId, tuple[CalibrationPoint, ...]] = Field(
        default_factory=dict
    )
    mandatory_comm_stages_by_seat: dict[SeatId, int] = Field(default_factory=dict)
    ground_truth_labels: dict[str, Any] = Field(default_factory=dict)
    hindsight_target: HindsightTarget | None = None

    @field_validator(
        "seat_outcomes",
        "utterances_by_seat",
        "public_utterances_by_seat",
        "group_utterances_by_seat",
        "worlds",
        "cognitive_traces",
        "telemetry_by_seat",
        "calibration_points_by_seat",
        "mandatory_comm_stages_by_seat",
        "ground_truth_labels",
        mode="before",
    )
    @classmethod
    def _coerce_mapping(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return dict(value)
        return value

    def outcomes_for_seats(self, seats: Sequence[SeatId]) -> dict[SeatId, SeatOutcome]:
        return {
            str(seat): self.seat_outcomes[str(seat)]
            for seat in seats
            if str(seat) in self.seat_outcomes
        }


def event_visible_to(event: ObservationEvent, seat_id: str) -> bool:
    """Returns whether a seat is a legitimate recipient of an observation."""
    seat = str(seat_id)
    if event.scope == "public":
        return True
    if event.scope == "group":
        return seat in {str(member) for member in event.group_members}
    if event.scope == "chain":
        return seat in {str(member) for member in event.chain}
    return False


def observations_for_seat(
    events: Sequence[ObservationEvent], seat_id: str
) -> tuple[ObservationEvent, ...]:
    """Filters a global observation batch to one seat's private view."""
    return tuple(event for event in events if event_visible_to(event, seat_id))


def stage_summary(stage: StageSpec) -> dict[str, Any]:
    """JSON-safe summary used by prompts, CLI output, and archive records."""
    return {
        "stage_id": stage.stage_id,
        "step": int(stage.step),
        "kind": stage.kind,
        "modality": stage.modality,
        "actors": list(stage.actor_ids),
        "actions": list(stage.action_ids),
        "channel_id": stage.channel.channel_id if stage.channel is not None else None,
        "channel_scope": stage.channel.scope if stage.channel is not None else None,
        "terminal": bool(stage.terminal),
    }


def _resolve_stage_actors(env: EpisodeEnv, stage: StageSpec) -> tuple[SeatId, ...]:
    if stage.actor_ids:
        return tuple(str(actor) for actor in stage.actor_ids)
    if stage.kind in {"sequential", "simultaneous"}:
        return tuple(str(actor) for actor in env.participants())
    return ()


def _ground_truth_targets(env: EpisodeEnv) -> tuple[GroundTruthTarget, ...]:
    targets: list[GroundTruthTarget] = []
    for entity_id, labels in env.ground_truth_labels().items():
        if isinstance(labels, str):
            true_labels = frozenset({str(labels)})
        else:
            true_labels = frozenset(str(label) for label in labels)
        if not true_labels:
            continue
        targets.append(
            GroundTruthTarget(entity_id=str(entity_id), true_labels=true_labels)
        )
    return tuple(targets)


def _coarse_ground_truth_targets(env: CoarseLabelEnv) -> tuple[GroundTruthTarget, ...]:
    targets: list[GroundTruthTarget] = []
    for entity_id, labels in env.coarse_ground_truth_labels().items():
        if isinstance(labels, str):
            true_labels = frozenset({str(labels)})
        else:
            true_labels = frozenset(str(label) for label in labels)
        if not true_labels:
            continue
        targets.append(
            GroundTruthTarget(entity_id=str(entity_id), true_labels=true_labels)
        )
    return tuple(targets)


def _attach_calibration(
    trace: EpisodeCognitiveTrace | None,
    points: tuple[CalibrationPoint, ...],
) -> EpisodeCognitiveTrace | None:
    """Attaches per-step calibration points to a typed ``EpisodeCognitiveTrace``."""
    if trace is None or not points:
        return trace
    if isinstance(trace, EpisodeCognitiveTrace):
        return trace.model_copy(update={"calibration_points": tuple(points)})
    return trace


def _validate_decision(
    decision: Any,
    *,
    actor: str,
    stage: StageSpec,
    legal_ids: set[str],
) -> TurnDecision:
    if not isinstance(decision, TurnDecision):
        raise TypeError(
            f"agent {actor!r} returned {type(decision).__name__}, not TurnDecision"
        )
    if str(decision.actor_id) != actor:
        raise ValueError(
            f"agent {actor!r} returned a decision for {decision.actor_id!r}"
        )
    if str(decision.stage_id) != stage.stage_id:
        raise ValueError(
            f"agent {actor!r} returned a decision for stage "
            f"{decision.stage_id!r}, expected {stage.stage_id!r}"
        )
    if decision.action_id is not None and decision.action_id not in legal_ids:
        raise ValueError(
            f"agent {actor!r} chose illegal action {decision.action_id!r}"
        )
    return decision


class MatchDriver:
    """Drives one multi-seat match with strict POV isolation and pooled parallelism."""

    def __init__(
        self,
        env: EpisodeEnv,
        agents: Mapping[SeatId, EpistemicParticipant],
        *,
        max_stages: int = 2_000,
        record_calibration: bool = True,
        max_parallel_actors: int = 1,
    ) -> None:
        self.env = env
        self.agents = agents
        self.max_stages = int(max_stages)
        self.record_calibration = bool(record_calibration)
        self.max_parallel_actors = max(1, int(max_parallel_actors))
        self.participants = tuple(str(participant) for participant in env.participants())
        missing = [seat for seat in self.participants if seat not in agents]
        if missing:
            raise KeyError(f"missing agents for participants: {missing}")

        self._transcript: list[str] = []
        self._public_events: list[str] = []
        self._utterances_by_seat: dict[str, list[str]] = {seat: [] for seat in self.participants}
        self._public_utterances_by_seat: dict[str, list[str]] = {
            seat: [] for seat in self.participants
        }
        self._group_utterances_by_seat: dict[str, list[str]] = {
            seat: [] for seat in self.participants
        }
        self._communication_stages_seen = 0
        self._mandatory_comm_stages_by_seat: dict[str, int] = {
            seat: 0 for seat in self.participants
        }
        self._evaluator = CalibrationEvaluator() if self.record_calibration else None
        self._side_evaluator = (
            CalibrationEvaluator()
            if self.record_calibration and isinstance(env, CoarseLabelEnv)
            else None
        )
        self._pool: ThreadPoolExecutor | None = None
        self._pool_workers = 0

    def _get_actor_pool(self, desired_workers: int) -> ThreadPoolExecutor:
        if self._pool is None:
            pool_size = max(desired_workers, min(self.max_parallel_actors, len(self.participants)))
            self._pool_workers = max(1, pool_size)
            self._pool = ThreadPoolExecutor(max_workers=self._pool_workers)
        return self._pool

    def _score_calibration(self, step: int) -> None:
        if self._evaluator is not None:
            targets = _ground_truth_targets(self.env)
            if targets:
                for seat in self.participants:
                    view = self.agents[seat].belief_view()
                    if view is not None:
                        self._evaluator.evaluate_step(step, view, targets)
        if self._side_evaluator is not None and isinstance(self.env, CoarseLabelEnv):
            coarse_targets = _coarse_ground_truth_targets(self.env)
            if coarse_targets:
                for seat in self.participants:
                    view = self.agents[seat].belief_view()
                    if view is not None:
                        self._side_evaluator.evaluate_step(step, view, coarse_targets)

    def _initialize_participants(self) -> None:
        for seat in self.participants:
            self.agents[seat].initialize_epistemics(self.env.epistemic_seed(seat))
        initial_events = tuple(self.env.initial_observations())
        self._public_events.extend(
            str(event.summary)
            for event in initial_events
            if event.scope == "public" and event.summary
        )
        for seat in self.participants:
            visible = observations_for_seat(initial_events, seat)
            if visible:
                self.agents[seat].observe(visible)

    def _prepare_stage_actors(
        self, stage: StageSpec
    ) -> list[tuple[str, tuple[ActionCandidate, ...], TurnContext, set[str]]]:
        actors = _resolve_stage_actors(self.env, stage)
        if not actors:
            raise ValueError(f"stage {stage.stage_id!r} has no actors")
        views = {actor: self.agents[actor].belief_view() for actor in actors}
        is_comm_stage = (
            stage.channel is not None or stage.modality in {"communication", "joint"}
        )
        prepared: list[tuple[str, tuple[ActionCandidate, ...], TurnContext, set[str]]] = []
        for actor in actors:
            legal = tuple(
                self.env.legal_actions(actor, stage, belief_view=views[actor])
            )
            if not legal:
                raise ValueError(
                    f"stage {stage.stage_id!r} has no legal actions for actor {actor!r}"
                )
            comm_goals = (
                tuple(self.env.communication_goals(actor, stage, belief_view=views[actor]))
                if is_comm_stage
                else ()
            )
            speech_preview_fn: Callable[[str], tuple[BeliefUpdateOp, ...]] | None = None
            if is_comm_stage and isinstance(self.env, SpeechPreviewEnv):
                def _make_preview_fn(
                    preview_env: SpeechPreviewEnv,
                    preview_actor: SeatId,
                    preview_stage: StageSpec,
                ) -> Callable[[str], tuple[BeliefUpdateOp, ...]]:
                    return lambda draft_text: preview_env.preview_speech_ops(
                        preview_actor, preview_stage, draft_text
                    )

                speech_preview_fn = _make_preview_fn(self.env, actor, stage)
            actor_stimulus = (
                self.env.actor_stimulus(actor, stage)
                if isinstance(self.env, ActorStimulusEnv)
                else ""
            )
            context = TurnContext(
                step=int(stage.step),
                participants=self.participants,
                sanitizer=self.env.sanitizer_for(actor, stage),
                communication_goals=comm_goals,
                speech_preview_fn=speech_preview_fn,
                actor_stimulus=str(actor_stimulus or ""),
            )
            legal_ids = {candidate.action_id for candidate in legal}
            prepared.append((actor, legal, context, legal_ids))
        return prepared

    def _decide_stage(
        self,
        stage: StageSpec,
        prepared: Sequence[tuple[str, tuple[ActionCandidate, ...], TurnContext, set[str]]],
    ) -> tuple[TurnDecision, ...]:
        parallel_workers = min(self.max_parallel_actors, len(prepared))
        if stage.kind == "simultaneous" and parallel_workers > 1:
            def _run_actor(
                ctx: contextvars.Context,
                actor_id: str,
                stage_spec: StageSpec,
                legal_tuple: tuple[ActionCandidate, ...],
                turn_ctx: TurnContext,
            ) -> TurnDecision:
                return ctx.run(
                    self.agents[actor_id].decide,
                    stage_spec,
                    legal_tuple,
                    context=turn_ctx,
                )

            pool = self._get_actor_pool(parallel_workers)
            futures = [
                pool.submit(
                    _run_actor,
                    contextvars.copy_context(),
                    actor,
                    stage,
                    legal,
                    context,
                )
                for actor, legal, context, _legal_ids in prepared
            ]
            raw_decisions = [future.result() for future in futures]
            return tuple(
                _validate_decision(
                    raw_decision,
                    actor=actor,
                    stage=stage,
                    legal_ids=legal_ids,
                )
                for raw_decision, (actor, _legal, _context, legal_ids) in zip(
                    raw_decisions, prepared, strict=True
                )
            )
        return tuple(
            _validate_decision(
                self.agents[actor].decide(stage, legal, context=context),
                actor=actor,
                stage=stage,
                legal_ids=legal_ids,
            )
            for actor, legal, context, legal_ids in prepared
        )

    def _record_stage_utterances(
        self,
        stage: StageSpec,
        decisions: Sequence[TurnDecision],
        events: Sequence[ObservationEvent],
    ) -> None:
        if stage.channel is not None or stage.modality in {"communication", "joint"}:
            self._communication_stages_seen += 1
            scope = stage.channel.scope if stage.channel is not None else "public"
            if scope == "public" and (stage.channel is None or bool(stage.channel.mandatory)):
                communication_actors = (
                    tuple(str(actor) for actor in stage.actor_ids)
                    or _resolve_stage_actors(self.env, stage)
                    or self.participants
                )
                for actor in communication_actors:
                    self._mandatory_comm_stages_by_seat[actor] = (
                        self._mandatory_comm_stages_by_seat.get(actor, 0) + 1
                    )
        self._public_events.extend(
            str(event.summary)
            for event in events
            if event.scope == "public" and event.summary
        )

        event_utterance_actors = {
            str(event.actor_id)
            for event in events
            if event.actor_id is not None and event.utterance_text
        }
        stage_utterance_keys: set[tuple[str, str]] = set()
        for decision in decisions:
            actor = str(decision.actor_id)
            if actor in event_utterance_actors:
                continue
            if decision.utterance is None or not decision.utterance.text:
                continue
            text = str(decision.utterance.text)
            scope = stage.channel.scope if stage.channel is not None else "public"
            key = (actor, text)
            if key in stage_utterance_keys:
                continue
            stage_utterance_keys.add(key)
            self._utterances_by_seat.setdefault(actor, []).append(text)
            if scope == "public":
                self._transcript.append(text)
                self._public_utterances_by_seat.setdefault(actor, []).append(text)
            else:
                self._group_utterances_by_seat.setdefault(actor, []).append(text)
        for event in events:
            if event.actor_id is None or not event.utterance_text:
                continue
            actor = str(event.actor_id)
            text = str(event.utterance_text)
            key = (actor, text)
            if key in stage_utterance_keys:
                continue
            stage_utterance_keys.add(key)
            self._utterances_by_seat.setdefault(actor, []).append(text)
            if event.scope == "public":
                self._transcript.append(text)
                self._public_utterances_by_seat.setdefault(actor, []).append(text)
            else:
                self._group_utterances_by_seat.setdefault(actor, []).append(text)

    def _finalize_record(
        self,
        *,
        stage_count: int,
        steps_completed: int,
        termination_reason: str,
    ) -> MatchRecord:
        raw_outcomes = dict(self.env.seat_outcomes())
        final_ground_truth = dict(self.env.ground_truth_labels())
        seat_outcomes: dict[str, SeatOutcome] = {}
        worlds: dict[str, Any] = {}
        traces: dict[str, Any] = {}
        telemetry_by_seat: dict[str, AgentTelemetry] = {}
        points_by_seat: dict[str, tuple[CalibrationPoint, ...]] = {}

        for seat in self.participants:
            outcome = raw_outcomes[seat]
            if self._evaluator is not None:
                summary = self._evaluator.summary(seat)
                side_summary = (
                    self._side_evaluator.summary(seat)
                    if self._side_evaluator is not None
                    else None
                )
                outcome = outcome.model_copy(
                    update={
                        "brier_count": int(outcome.brier_count) + int(summary.brier_count),
                        "brier_sum": float(outcome.brier_sum) + float(summary.brier_sum),
                        "side_brier_count": int(outcome.side_brier_count)
                        + (int(side_summary.brier_count) if side_summary is not None else 0),
                        "side_brier_sum": float(outcome.side_brier_sum)
                        + (float(side_summary.brier_sum) if side_summary is not None else 0.0),
                        "log_loss_sum": float(outcome.log_loss_sum) + float(summary.log_loss_sum),
                        "ece": float(summary.ece),
                    }
                )
                points = self._evaluator.points_for(seat)
                if not points and self._side_evaluator is not None:
                    points = self._side_evaluator.points_for(seat)
                points_by_seat[seat] = points
            seat_outcomes[seat] = outcome
            self.agents[seat].finish_match(outcome)
            world = self.agents[seat].exported_world()
            if world is not None:
                worlds[seat] = world
            trace = self.agents[seat].cognitive_trace()
            if trace is not None:
                traces[seat] = _attach_calibration(trace, points_by_seat.get(seat, ()))
            seat_telemetry = self.agents[seat].telemetry()
            if seat_telemetry is not None:
                telemetry_by_seat[seat] = seat_telemetry

        return MatchRecord(
            seat_outcomes=seat_outcomes,
            stage_count=stage_count,
            steps_completed=steps_completed,
            transcript=tuple(self._transcript),
            public_events=tuple(self._public_events),
            utterances_by_seat={
                seat: tuple(lines) for seat, lines in self._utterances_by_seat.items()
            },
            public_utterances_by_seat={
                seat: tuple(lines) for seat, lines in self._public_utterances_by_seat.items()
            },
            group_utterances_by_seat={
                seat: tuple(lines) for seat, lines in self._group_utterances_by_seat.items()
            },
            communication_stages_seen=self._communication_stages_seen,
            mandatory_comm_stages_by_seat=self._mandatory_comm_stages_by_seat,
            termination_reason=termination_reason if self.env.is_terminal() else "stage_limit",
            worlds=worlds,
            cognitive_traces=traces,
            telemetry_by_seat=telemetry_by_seat,
            calibration_points_by_seat=points_by_seat,
            ground_truth_labels=final_ground_truth,
            hindsight_target=(
                self.env.hindsight_targets()
                if isinstance(self.env, HindsightEvaluatorEnv)
                else None
            ),
        )

    def run(self) -> MatchRecord:
        """Executes the full match loop and guarantees clean executor shutdown."""
        self._initialize_participants()
        stage_count = 0
        steps_completed = 0
        saw_deferred_calibration = False
        saw_post_observe_calibration = False
        termination_reason = "terminated"
        try:
            while True:
                stage = self.env.current_stage()
                if stage is None or stage.kind == "terminal" or stage.terminal:
                    break
                if stage_count >= self.max_stages:
                    termination_reason = "stage_limit"
                    break
                stage_count += 1

                decisions: tuple[TurnDecision, ...] = ()
                if stage.kind == "chance":
                    events = tuple(self.env.advance_chance(stage))
                else:
                    prepared = self._prepare_stage_actors(stage)
                    decisions = self._decide_stage(stage, prepared)
                    events = tuple(self.env.apply(decisions))

                self._record_stage_utterances(stage, decisions, events)

                if stage.calibration_timing == "pre_observe":
                    self._score_calibration(int(stage.step))
                elif stage.calibration_timing == "none":
                    saw_deferred_calibration = True

                for seat in self.participants:
                    visible = observations_for_seat(events, seat)
                    if visible:
                        self.agents[seat].observe(visible)

                if stage.calibration_timing == "post_observe":
                    saw_post_observe_calibration = True
                    self._score_calibration(int(stage.step))

                steps_completed += 1

            if saw_deferred_calibration and not saw_post_observe_calibration:
                self._score_calibration(int(steps_completed))

            return self._finalize_record(
                stage_count=stage_count,
                steps_completed=steps_completed,
                termination_reason=termination_reason,
            )
        finally:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None


def drive_match(
    env: EpisodeEnv,
    agents: Mapping[SeatId, EpistemicParticipant],
    *,
    max_stages: int = 2_000,
    record_calibration: bool = True,
    max_parallel_actors: int = 1,
) -> MatchRecord:
    """Drives an environment to termination while keeping every seat's view isolated."""
    return MatchDriver(
        env,
        agents,
        max_stages=max_stages,
        record_calibration=record_calibration,
        max_parallel_actors=max_parallel_actors,
    ).run()


__all__ = [
    "MatchDriver",
    "MatchRecord",
    "drive_match",
    "event_visible_to",
    "observations_for_seat",
    "stage_summary",
]
