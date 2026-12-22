"""Domain-general turn-and-observation match driver.

The driver owns the step loop between an :class:`MultiAgentEnvPlugin` and its
seat agents.  It is deliberately free of environment vocabulary: visibility is
decided exclusively by the universal scope fields on ``ObservationEvent``.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .env_protocol import AgentParticipant, MultiAgentEnvPlugin
from .types import (
    ActionCandidate,
    BeliefView,
    ObservationEvent,
    SeatMatchMetrics,
    StageSpec,
    TurnDecision,
)


@dataclass(frozen=True)
class MatchRecord:
    """Result of one driven match with all seat-scoped metrics preserved."""

    seat_metrics: Mapping[str, SeatMatchMetrics]
    stage_count: int = 0
    steps_completed: int = 0
    transcript: tuple[str, ...] = ()
    public_events: tuple[str, ...] = ()
    speech_by_seat: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    winner_side: str | None = None
    termination_reason: str = "terminated"
    worlds: Mapping[str, Any] = field(default_factory=dict)

    def candidate_metrics(self, candidate_seats: Sequence[str]) -> dict[str, SeatMatchMetrics]:
        return {
            str(seat): self.seat_metrics[str(seat)]
            for seat in candidate_seats
            if str(seat) in self.seat_metrics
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


def _initial_observations(plugin: MultiAgentEnvPlugin) -> tuple[ObservationEvent, ...]:
    initial = getattr(plugin, "initial_observations", None)
    if not callable(initial):
        return ()
    raw = initial()
    if raw is None:
        return ()
    return tuple(ObservationEvent.model_validate(event) for event in raw)


def _winner_side(plugin: MultiAgentEnvPlugin) -> str | None:
    resolver = getattr(plugin, "winner_side", None)
    if not callable(resolver):
        return None
    try:
        value = resolver()
    except (KeyError, ValueError):
        return None
    return None if value is None else str(value)


def _resolve_stage_actors(plugin: MultiAgentEnvPlugin, stage: StageSpec) -> tuple[str, ...]:
    if stage.actor_ids:
        return tuple(str(actor) for actor in stage.actor_ids)
    if stage.kind == "terminal":
        return ()
    return tuple(str(actor) for actor in plugin.participants())


def _accepts_belief_view(plugin: MultiAgentEnvPlugin) -> bool:
    try:
        sig = inspect.signature(plugin.legal_actions)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == "belief_view" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _legal_actions_for(
    plugin: MultiAgentEnvPlugin,
    actor: str,
    stage: StageSpec,
    *,
    belief_view: BeliefView | None,
    pass_belief_view: bool,
) -> tuple[ActionCandidate, ...]:
    if pass_belief_view:
        return tuple(plugin.legal_actions(actor, stage, belief_view=belief_view))
    return tuple(plugin.legal_actions(actor, stage))


def _agent_belief_view(agent: AgentParticipant) -> BeliefView | None:
    getter = getattr(agent, "belief_view", None)
    if not callable(getter):
        return None
    view = getter()
    return view if isinstance(view, BeliefView) else None


def _seed_agent_beliefs(
    plugin: MultiAgentEnvPlugin,
    agents: Mapping[str, AgentParticipant],
    participants: Sequence[str],
) -> None:
    """Seeds agents from plugin initial belief spaces before step-0 observations arrive."""
    provider = getattr(plugin, "initial_belief_spaces", None) or getattr(
        plugin, "belief_spaces", None
    )
    if not callable(provider):
        return
    for seat in participants:
        agent = agents[seat]
        ensure = getattr(agent, "_ensure_reasoning", None)
        if not callable(ensure):
            continue
        try:
            spaces = provider(seat)
        except (KeyError, ValueError):
            continue
        if isinstance(spaces, Mapping):
            ensure({"belief_spaces": dict(spaces)})


def drive_match(
    plugin: MultiAgentEnvPlugin,
    agents: Mapping[str, AgentParticipant],
    *,
    max_stages: int = 2_000,
    deliver_initial: bool = True,
) -> MatchRecord:
    """Drives a plugin to termination while keeping every seat's view isolated.

    The plugin returns a global event batch from ``apply``.  Each agent receives
    only events whose ``scope`` names it, so group/chain secrets cannot be
    accidentally copied into another seat's private world by the orchestrator.
    """
    participants = tuple(str(participant) for participant in plugin.participants())
    missing = [seat for seat in participants if seat not in agents]
    if missing:
        raise KeyError(f"missing agents for participants: {missing}")

    transcript: list[str] = []
    public_events: list[str] = []
    speech_by_seat: dict[str, list[str]] = {seat: [] for seat in participants}
    _seed_agent_beliefs(plugin, agents, participants)
    if deliver_initial:
        initial_events = _initial_observations(plugin)
        public_events.extend(
            str(event.summary)
            for event in initial_events
            if event.scope == "public" and event.kind != "public_speech" and event.summary
        )
        for seat in participants:
            visible = observations_for_seat(initial_events, seat)
            if visible:
                agents[seat].observe(visible)

    pass_belief_view = _accepts_belief_view(plugin)
    stage_count = 0
    steps_completed = 0

    while not plugin.is_terminal():
        stage = plugin.current_stage()
        if stage is None:
            break
        if stage_count >= int(max_stages):
            raise RuntimeError(
                f"match did not terminate within {max_stages} stages at {stage.stage_id!r}"
            )
        stage_count += 1
        actors = _resolve_stage_actors(plugin, stage)
        if not actors:
            if stage.terminal:
                break
            raise ValueError(f"stage {stage.stage_id!r} has no actors")

        decisions: list[TurnDecision] = []
        for actor in actors:
            belief_view = _agent_belief_view(agents[actor])
            legal = _legal_actions_for(
                plugin,
                actor,
                stage,
                belief_view=belief_view,
                pass_belief_view=pass_belief_view,
            )
            if not legal:
                raise ValueError(
                    f"stage {stage.stage_id!r} has no legal actions for actor {actor!r}"
                )
            context: dict[str, Any] = {
                "stage_id": stage.stage_id,
                "stage_kind": stage.kind,
                "stage_metadata": dict(stage.metadata),
                "participants": participants,
            }
            space_provider = getattr(plugin, "initial_belief_spaces", None) or getattr(
                plugin, "belief_spaces", None
            )
            if callable(space_provider):
                try:
                    spaces = space_provider(actor)
                except (KeyError, ValueError):
                    spaces = None
                if isinstance(spaces, Mapping):
                    context["belief_spaces"] = dict(spaces)
            sanitizer_factory = getattr(plugin, "sanitizer_for", None)
            if callable(sanitizer_factory):
                context["sanitizer"] = sanitizer_factory(actor, stage)
            decision = agents[actor].decide(stage, legal, context=context)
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
                    f"agent {actor!r} returned a decision for stage {decision.stage_id!r}, "
                    f"expected {stage.stage_id!r}"
                )
            decisions.append(decision)

        events = plugin.apply(tuple(decisions))
        public_events.extend(
            str(event.summary)
            for event in events
            if event.scope == "public" and event.kind != "public_speech" and event.summary
        )
        public_speech = [
            event
            for event in events
            if event.scope == "public" and event.kind == "public_speech"
        ]
        scoped_speech = [
            event
            for event in events
            if event.scope != "public"
            and (
                event.kind in {"group_speech", "private_speech"}
                or bool(event.payload.get("speech"))
            )
        ]
        if public_speech or scoped_speech:
            for event in public_speech:
                if event.summary:
                    text = str(event.summary)
                    transcript.append(text)
                    if event.actor_id is not None:
                        speech_by_seat.setdefault(str(event.actor_id), []).append(text)
            for event in scoped_speech:
                raw_text = event.payload.get("utterance", event.summary)
                if raw_text and event.actor_id is not None:
                    speech_by_seat.setdefault(str(event.actor_id), []).append(str(raw_text))
        else:
            for decision in decisions:
                if decision.public_text:
                    text = str(decision.public_text)
                    transcript.append(text)
                    speech_by_seat.setdefault(str(decision.actor_id), []).append(text)
        for seat in participants:
            visible = observations_for_seat(events, seat)
            if visible:
                agents[seat].observe(visible)
        record_beliefs = getattr(plugin, "record_agent_beliefs", None)
        if callable(record_beliefs):
            record_beliefs(agents, events)
        steps_completed += 1

    seat_metrics = {
        str(seat): metric
        for seat, metric in dict(plugin.seat_metrics()).items()
    }
    worlds: dict[str, Any] = {}
    for seat in participants:
        agent = agents[seat]
        agent.finish_match(seat_metrics[seat])
        world = getattr(agent, "world", None)
        if world is not None:
            worlds[str(seat)] = world

    return MatchRecord(
        seat_metrics=seat_metrics,
        stage_count=stage_count,
        steps_completed=steps_completed,
        transcript=tuple(transcript),
        public_events=tuple(public_events),
        speech_by_seat={seat: tuple(lines) for seat, lines in speech_by_seat.items()},
        winner_side=_winner_side(plugin),
        termination_reason="terminated" if plugin.is_terminal() else "stage_limit",
        worlds=worlds,
    )


def stage_summary(stage: StageSpec) -> dict[str, Any]:
    """JSON-safe summary used by prompts, CLI output, and archive records."""
    return {
        "stage_id": stage.stage_id,
        "kind": stage.kind,
        "actors": list(stage.actor_ids),
        "actions": list(stage.action_ids),
        "terminal": bool(stage.terminal),
    }


__all__ = [
    "MatchRecord",
    "drive_match",
    "event_visible_to",
    "observations_for_seat",
    "stage_summary",
]
