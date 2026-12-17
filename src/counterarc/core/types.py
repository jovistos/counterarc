"""Domain-general value types shared by CounterArc core layers.

Nothing in this module knows about any particular environment, faction label,
or game phase. Environment plugins translate their rules into these universal
stage, action, and observation containers.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

StageKind = Literal["sequential", "simultaneous", "chance", "terminal"]
ObservationScope = Literal["public", "group", "chain"]
Side = Literal["good", "evil", "neutral"]


class StageSpec(BaseModel):
    """A single decision or chance point in a match.

    ``kind`` captures who moves and when: one actor at a time (``sequential``),
    all actors at once (``simultaneous``), nature (``chance``), or the end of a
    match (``terminal``). ``metadata`` is intentionally free-form so plugins can
    carry rules data without leaking domain terms into the core.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage_id: str
    kind: StageKind
    actor_ids: tuple[str, ...] = ()
    action_ids: tuple[str, ...] = ()
    terminal: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class ActionCandidate(BaseModel):
    """One legal action supplied to an agent for appraisal.

    ``public_observation`` describes what the public table would learn if this
    action were taken. It is deliberately expressed as data (for example
    per-label likelihoods) so the runtime can update a ``ConstraintSpace``
    without importing the plugin.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_id: str
    actor_id: str | None = None
    label: str = ""
    legal: bool = True
    public_observation: dict[str, Any] = Field(default_factory=dict)
    outcome_branches: tuple[dict[str, Any], ...] = ()
    terminal: bool = False
    catastrophic: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class ObservationEvent(BaseModel):
    """A private, group, or public observation emitted by an environment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    step: int = 0
    kind: str = "observation"
    actor_id: str | None = None
    summary: str = ""
    scope: ObservationScope = "public"
    group_members: tuple[str, ...] = ()
    chain: tuple[str, ...] = ()
    payload: dict[str, Any] = Field(default_factory=dict)


class TurnDecision(BaseModel):
    """An actor's chosen action plus optional public speech."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    actor_id: str
    stage_id: str
    action_id: str | None = None
    public_text: str = ""
    commitments: tuple[dict[str, Any], ...] = ()
    reasoning: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class SeatMatchMetrics(BaseModel):
    """Strictly seat-scoped match diagnostics.

    Higher-level metrics (win rates, calibration, task counters) travel in
    ``counters`` and ``sums`` so the core does not need a vocabulary for every
    environment's failure modes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    seat_id: str
    role_label: str = ""
    side: Side = "neutral"
    games: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    counters: dict[str, int] = Field(default_factory=dict)
    sums: dict[str, float] = Field(default_factory=dict)
    brier_count: int = 0
    brier_sum: float = 0.0

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def brier_score(self) -> float | None:
        return self.brier_sum / self.brier_count if self.brier_count else None
