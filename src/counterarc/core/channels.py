"""Typed stage, channel, and utterance contracts.

Communication is a first-class structural feature of a stage rather than an
implicit string convention (such as ``action_id == "speak"`` or a
``metadata["speech"]`` key).  A stage declares its channel, modality, actor
set, and legal action ids; an utterance declares the channel it is addressed
to and the structured speech acts it commits to.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .topology import SeatId

ObservationScope = Literal["public", "group", "chain"]
DiscourseMode = Literal["persuasion", "signaling", "negotiation"]
StageKind = Literal["sequential", "simultaneous", "chance", "terminal"]
StageModality = Literal["action", "communication", "joint", "chance", "terminal"]
CalibrationTiming = Literal["pre_observe", "post_observe", "none"]


class ChannelSpec(BaseModel):
    """A named communication channel carried by a stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    channel_id: str
    scope: ObservationScope = "public"
    recipients: tuple[SeatId, ...] = ()
    audience_space_id: str = "public"
    mandatory: bool = True
    discourse_mode: DiscourseMode = "persuasion"


class StageSpec(BaseModel):
    """One decision or chance point in a match."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage_id: str
    step: int
    kind: StageKind
    modality: StageModality = "action"
    actor_ids: tuple[SeatId, ...] = ()
    action_ids: tuple[str, ...] = ()
    channel: ChannelSpec | None = None
    stimulus: str = ""
    terminal: bool = False
    calibration_timing: CalibrationTiming = "pre_observe"
    domain_context: dict[str, Any] = Field(default_factory=dict)


class SpeechActSpec(BaseModel):
    """A structured commitment-bearing act inside an utterance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    predicate: str
    polarity: Literal["affirm", "deny", "include", "exclude", "promise"]
    target_ids: tuple[str, ...] = ()
    summary: str = ""


class UtteranceSubmission(BaseModel):
    """An actor's utterance on one channel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    channel_id: str
    speech_acts: tuple[SpeechActSpec, ...] = ()


class TurnDecision(BaseModel):
    """An actor's chosen action plus optional utterance and reasoning."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    actor_id: SeatId
    stage_id: str
    action_id: str | None = None
    utterance: UtteranceSubmission | None = None
    reasoning: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SeatOutcome(BaseModel):
    """Strictly seat-scoped outcome and diagnostics for one match."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seat_id: SeatId
    faction_id: str
    role_label: str = ""
    raw_utility: float = 0.0
    normalized_utility: float = 0.5
    games: int = 1
    wins: int = 0
    losses: int = 0
    draws: int = 0
    counters: dict[str, int] = Field(default_factory=dict)
    sums: dict[str, float] = Field(default_factory=dict)
    brier_count: int = 0
    brier_sum: float = 0.0
    side_brier_count: int = 0
    side_brier_sum: float = 0.0
    log_loss_sum: float = 0.0
    ece: float = 0.0


__all__ = [
    "CalibrationTiming",
    "ChannelSpec",
    "DiscourseMode",
    "ObservationScope",
    "SeatOutcome",
    "SpeechActSpec",
    "StageKind",
    "StageModality",
    "StageSpec",
    "TurnDecision",
    "UtteranceSubmission",
]
