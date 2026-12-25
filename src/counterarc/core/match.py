"""Domain-general turn-and-observation match driver.

The driver owns the step loop between an :class:`EpisodeEnv` and its seat
participants.  Visibility is decided exclusively by the universal scope fields
on ``ObservationEvent``; there are no optional-method tunnels and no
environment vocabulary.
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, is_dataclass, replace
from typing import Any, cast

from .calibration import CalibrationEvaluator, CalibrationPoint, GroundTruthTarget
from .channels import SeatOutcome, StageSpec, TurnDecision
from .epistemic_ir import BeliefUpdateOp, ObservationEvent
from .ports import (
    ActorStimulusEnv,
    CoarseLabelEnv,
    EpisodeEnv,
    EpistemicParticipant,
    SpeechPreviewEnv,
    TurnContext,
)
from .topology import SeatId


@dataclass(frozen=True)
class MatchRecord:
    """Result of one driven match with all seat-scoped diagnostics preserved."""

    seat_outcomes: Mapping[SeatId, SeatOutcome]
    stage_count: int = 0
    steps_completed: int = 0
    transcript: tuple[str, ...] = ()
    public_events: tuple[str, ...] = ()
    utterances_by_seat: Mapping[SeatId, tuple[str, ...]] = field(default_factory=dict)
    public_utterances_by_seat: Mapping[SeatId, tuple[str, ...]] = field(default_factory=dict)
    group_utterances_by_seat: Mapping[SeatId, tuple[str, ...]] = field(default_factory=dict)
    communication_stages_seen: int = 0
    termination_reason: str = "terminated"
    worlds: Mapping[str, Any] = field(default_factory=dict)
    cognitive_traces: Mapping[str, Any] = field(default_factory=dict)
    calibration_points_by_seat: Mapping[SeatId, tuple[CalibrationPoint, ...]] = field(
        default_factory=dict
    )
    mandatory_comm_stages_by_seat: Mapping[SeatId, int] = field(default_factory=dict)
    ground_truth_labels: Mapping[str, Any] = field(default_factory=dict)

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


def _attach_calibration(trace: Any, points: tuple[CalibrationPoint, ...]) -> Any:
    """Attaches per-step calibration points to a dataclass trace when it supports them."""
    if trace is None or not points or not is_dataclass(trace):
        return trace
    field_names = {item.name for item in trace.__dataclass_fields__.values()}
    if "calibration_points" not in field_names:
        return trace
    return replace(cast(Any, trace), calibration_points=tuple(points))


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


def drive_match(
    env: EpisodeEnv,
    agents: Mapping[SeatId, EpistemicParticipant],
    *,
    max_stages: int = 2_000,
    record_calibration: bool = True,
    max_parallel_actors: int = 1,
) -> MatchRecord:
    """Drives an environment to termination while keeping every seat's view isolated."""
    participants = tuple(str(participant) for participant in env.participants())
    missing = [seat for seat in participants if seat not in agents]
    if missing:
        raise KeyError(f"missing agents for participants: {missing}")

    transcript: list[str] = []
    public_events: list[str] = []
    utterances_by_seat: dict[str, list[str]] = {seat: [] for seat in participants}
    public_utterances_by_seat: dict[str, list[str]] = {seat: [] for seat in participants}
    group_utterances_by_seat: dict[str, list[str]] = {seat: [] for seat in participants}
    communication_stages_seen = 0
    mandatory_comm_stages_by_seat: dict[str, int] = {seat: 0 for seat in participants}
    evaluator = CalibrationEvaluator() if record_calibration else None
    side_evaluator = (
        CalibrationEvaluator()
        if record_calibration and isinstance(env, CoarseLabelEnv)
        else None
    )

    def _score_calibration(step: int) -> None:
        if evaluator is not None:
            targets = _ground_truth_targets(env)
            if targets:
                for seat in participants:
                    view = agents[seat].belief_view()
                    if view is not None:
                        evaluator.evaluate_step(step, view, targets)
        if side_evaluator is not None and isinstance(env, CoarseLabelEnv):
            coarse_targets = _coarse_ground_truth_targets(env)
            if coarse_targets:
                for seat in participants:
                    view = agents[seat].belief_view()
                    if view is not None:
                        side_evaluator.evaluate_step(step, view, coarse_targets)

    for seat in participants:
        agents[seat].initialize_epistemics(env.epistemic_seed(seat))

    initial_events = tuple(env.initial_observations())
    public_events.extend(
        str(event.summary)
        for event in initial_events
        if event.scope == "public" and event.summary
    )
    for seat in participants:
        visible = observations_for_seat(initial_events, seat)
        if visible:
            agents[seat].observe(visible)

    stage_count = 0
    steps_completed = 0
    saw_deferred_calibration = False
    saw_post_observe_calibration = False
    termination_reason = "terminated"
    while True:
        stage = env.current_stage()
        if stage is None or stage.kind == "terminal" or stage.terminal:
            break
        if stage_count >= int(max_stages):
            termination_reason = "stage_limit"
            break
        stage_count += 1

        decisions: tuple[TurnDecision, ...] = ()
        if stage.kind == "chance":
            events = tuple(env.advance_chance(stage))
        else:
            actors = _resolve_stage_actors(env, stage)
            if not actors:
                raise ValueError(f"stage {stage.stage_id!r} has no actors")
            views = {
                actor: agents[actor].belief_view()
                for actor in actors
            }
            # Pre-compute legal actions, communication goals, and contexts on the
            # match thread so concurrent actor decide() calls never race on env state.
            prepared: list[tuple[str, tuple[Any, ...], TurnContext, set[str]]] = []
            for actor in actors:
                legal = tuple(
                    env.legal_actions(actor, stage, belief_view=views[actor])
                )
                if not legal:
                    raise ValueError(
                        f"stage {stage.stage_id!r} has no legal actions for actor {actor!r}"
                    )
                is_comm_stage = (
                    stage.channel is not None
                    or stage.modality in {"communication", "joint"}
                )
                comm_goals = (
                    tuple(env.communication_goals(actor, stage, belief_view=views[actor]))
                    if is_comm_stage
                    else ()
                )
                speech_preview_fn: Callable[[str], tuple[BeliefUpdateOp, ...]] | None = None
                if is_comm_stage and isinstance(env, SpeechPreviewEnv):
                    def _make_preview_fn(
                        preview_env: SpeechPreviewEnv,
                        preview_actor: SeatId,
                        preview_stage: StageSpec,
                    ) -> Callable[[str], tuple[BeliefUpdateOp, ...]]:
                        return lambda draft_text: preview_env.preview_speech_ops(
                            preview_actor, preview_stage, draft_text
                        )

                    speech_preview_fn = _make_preview_fn(env, actor, stage)
                actor_stimulus = (
                    env.actor_stimulus(actor, stage)
                    if isinstance(env, ActorStimulusEnv)
                    else ""
                )
                context = TurnContext(
                    step=int(stage.step),
                    participants=participants,
                    sanitizer=env.sanitizer_for(actor, stage),
                    communication_goals=comm_goals,
                    speech_preview_fn=speech_preview_fn,
                    actor_stimulus=str(actor_stimulus or ""),
                )
                legal_ids = {candidate.action_id for candidate in legal}
                prepared.append((actor, legal, context, legal_ids))

            parallel_workers = min(max(1, int(max_parallel_actors)), len(prepared))
            if stage.kind == "simultaneous" and parallel_workers > 1:
                def _run_actor(
                    ctx: contextvars.Context,
                    actor_id: str,
                    stage_spec: StageSpec,
                    legal_tuple: tuple[Any, ...],
                    turn_ctx: TurnContext,
                ) -> TurnDecision:
                    return ctx.run(
                        agents[actor_id].decide,
                        stage_spec,
                        legal_tuple,
                        context=turn_ctx,
                    )

                with ThreadPoolExecutor(max_workers=parallel_workers) as pool:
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
                resolved = [
                    _validate_decision(
                        raw_decision,
                        actor=actor,
                        stage=stage,
                        legal_ids=legal_ids,
                    )
                    for raw_decision, (actor, _legal, _context, legal_ids) in zip(
                        raw_decisions, prepared, strict=True
                    )
                ]
            else:
                resolved = []
                for actor, legal, context, legal_ids in prepared:
                    decision = agents[actor].decide(stage, legal, context=context)
                    resolved.append(
                        _validate_decision(
                            decision,
                            actor=actor,
                            stage=stage,
                            legal_ids=legal_ids,
                        )
                    )
            decisions = tuple(resolved)
            events = tuple(env.apply(decisions))

        if stage.channel is not None or stage.modality in {"communication", "joint"}:
            communication_stages_seen += 1
            scope = stage.channel.scope if stage.channel is not None else "public"
            if (
                scope == "public"
                and (stage.channel is None or bool(stage.channel.mandatory))
            ):
                communication_actors = (
                    tuple(str(actor) for actor in stage.actor_ids)
                    or _resolve_stage_actors(env, stage)
                    or participants
                )
                for actor in communication_actors:
                    mandatory_comm_stages_by_seat[actor] = (
                        mandatory_comm_stages_by_seat.get(actor, 0) + 1
                    )
        public_events.extend(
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
                # The environment's event is authoritative: it may have been
                # sanitized or reformatted before becoming observable.
                continue
            if decision.utterance is None or not decision.utterance.text:
                continue
            text = str(decision.utterance.text)
            scope = (
                stage.channel.scope
                if stage.channel is not None
                else "public"
            )
            key = (actor, text)
            if key in stage_utterance_keys:
                continue
            stage_utterance_keys.add(key)
            utterances_by_seat.setdefault(actor, []).append(text)
            if scope == "public":
                transcript.append(text)
                public_utterances_by_seat.setdefault(actor, []).append(text)
            else:
                group_utterances_by_seat.setdefault(actor, []).append(text)
        for event in events:
            if event.actor_id is None or not event.utterance_text:
                continue
            actor = str(event.actor_id)
            text = str(event.utterance_text)
            key = (actor, text)
            if key in stage_utterance_keys:
                continue
            stage_utterance_keys.add(key)
            utterances_by_seat.setdefault(actor, []).append(text)
            if event.scope == "public":
                transcript.append(text)
                public_utterances_by_seat.setdefault(actor, []).append(text)
            else:
                group_utterances_by_seat.setdefault(actor, []).append(text)

        # Score predictive beliefs *before* ingesting the current stage's
        # observation batch when calibration_timing == "pre_observe" (default),
        # so revealed labels never get scored against hindsight posteriors.
        if stage.calibration_timing == "pre_observe":
            _score_calibration(int(stage.step))
        elif stage.calibration_timing == "none":
            saw_deferred_calibration = True

        for seat in participants:
            visible = observations_for_seat(events, seat)
            if visible:
                agents[seat].observe(visible)

        if stage.calibration_timing == "post_observe":
            saw_post_observe_calibration = True
            _score_calibration(int(stage.step))

        steps_completed += 1

    # If an environment defers calibration to post-observe resolution stages
    # and the match terminated before any such stage occurred, score the final
    # predictive beliefs once so calibration is never silently empty.
    if saw_deferred_calibration and not saw_post_observe_calibration:
        _score_calibration(int(steps_completed))

    raw_outcomes = dict(env.seat_outcomes())
    final_ground_truth = dict(env.ground_truth_labels())
    seat_outcomes: dict[str, SeatOutcome] = {}
    worlds: dict[str, Any] = {}
    traces: dict[str, Any] = {}
    points_by_seat: dict[str, tuple[CalibrationPoint, ...]] = {}
    for seat in participants:
        outcome = raw_outcomes[seat]
        if evaluator is not None:
            summary = evaluator.summary(seat)
            side_summary = (
                side_evaluator.summary(seat) if side_evaluator is not None else None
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
            points = evaluator.points_for(seat)
            if not points and side_evaluator is not None:
                points = side_evaluator.points_for(seat)
            points_by_seat[seat] = points
        seat_outcomes[seat] = outcome
        agents[seat].finish_match(outcome)
        world = agents[seat].exported_world()
        if world is not None:
            worlds[seat] = world
        trace = agents[seat].cognitive_trace()
        if trace is not None:
            traces[seat] = _attach_calibration(trace, points_by_seat.get(seat, ()))

    return MatchRecord(
        seat_outcomes=seat_outcomes,
        stage_count=stage_count,
        steps_completed=steps_completed,
        transcript=tuple(transcript),
        public_events=tuple(public_events),
        utterances_by_seat={seat: tuple(lines) for seat, lines in utterances_by_seat.items()},
        public_utterances_by_seat={
            seat: tuple(lines) for seat, lines in public_utterances_by_seat.items()
        },
        group_utterances_by_seat={
            seat: tuple(lines) for seat, lines in group_utterances_by_seat.items()
        },
        communication_stages_seen=communication_stages_seen,
        mandatory_comm_stages_by_seat=mandatory_comm_stages_by_seat,
        termination_reason=termination_reason if env.is_terminal() else "stage_limit",
        worlds=worlds,
        cognitive_traces=traces,
        calibration_points_by_seat=points_by_seat,
        ground_truth_labels=final_ground_truth,
    )


__all__ = [
    "MatchRecord",
    "drive_match",
    "event_visible_to",
    "observations_for_seat",
    "stage_summary",
]
