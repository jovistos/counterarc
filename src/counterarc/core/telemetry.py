"""Typed per-seat agent telemetry and mutable turn-level collector.

Replaces untyped magic-string counter dicts and shared mutable ``slot_errors``
lists across the runtime, match driver, and league aggregates.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class AgentTelemetry(BaseModel):
    """Immutable snapshot of one seat's runtime counters and slot diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    speeches: int = 0
    actions: int = 0
    verification_sanitizations: int = 0
    speech_fallbacks: int = 0
    reasoning_fallbacks: int = 0
    slot_errors: tuple[str, ...] = ()

    def as_counter_dict(self) -> dict[str, int]:
        """Returns the integer counter fields for aggregate SeatOutcome metrics."""
        return {
            "speeches": int(self.speeches),
            "actions": int(self.actions),
            "verification_sanitizations": int(self.verification_sanitizations),
            "speech_fallbacks": int(self.speech_fallbacks),
            "reasoning_fallbacks": int(self.reasoning_fallbacks),
        }


class TurnTelemetryCollector:
    """Explicit mutable accumulator owned by one seat agent during a match."""

    def __init__(self) -> None:
        self.speeches: int = 0
        self.actions: int = 0
        self.verification_sanitizations: int = 0
        self.speech_fallbacks: int = 0
        self.reasoning_fallbacks: int = 0
        self.slot_errors: list[str] = []

    def record_speech(self, *, sanitized: bool = False, fallback: bool = False) -> None:
        self.speeches += 1
        if sanitized:
            self.verification_sanitizations += 1
        if fallback:
            self.speech_fallbacks += 1

    def record_action(self, *, fallback: bool = False) -> None:
        self.actions += 1
        if fallback:
            self.reasoning_fallbacks += 1

    def record_slot_error(self, message: str) -> None:
        self.slot_errors.append(str(message))

    def snapshot(self) -> AgentTelemetry:
        return AgentTelemetry(
            speeches=self.speeches,
            actions=self.actions,
            verification_sanitizations=self.verification_sanitizations,
            speech_fallbacks=self.speech_fallbacks,
            reasoning_fallbacks=self.reasoning_fallbacks,
            slot_errors=tuple(self.slot_errors),
        )

    def copy(self) -> TurnTelemetryCollector:
        cloned = TurnTelemetryCollector()
        cloned.speeches = self.speeches
        cloned.actions = self.actions
        cloned.verification_sanitizations = self.verification_sanitizations
        cloned.speech_fallbacks = self.speech_fallbacks
        cloned.reasoning_fallbacks = self.reasoning_fallbacks
        cloned.slot_errors = list(self.slot_errors)
        return cloned


__all__ = ["AgentTelemetry", "TurnTelemetryCollector"]
