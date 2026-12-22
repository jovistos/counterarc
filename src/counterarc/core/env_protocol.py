"""Environment and participant ports.

The runtime talks to every game through these two structural protocols. They
use only the universal value types in :mod:`counterarc.core.types`; no
social-deduction or fantasy-role vocabulary appears here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from .types import (
    ActionCandidate,
    BeliefView,
    ObservationEvent,
    SeatMatchMetrics,
    StageSpec,
    TurnDecision,
)


@runtime_checkable
class MultiAgentEnvPlugin(Protocol):
    """A multi-agent environment that can be driven turn by turn."""

    name: str

    def reset(self, *, seed: int | None = None) -> None:
        """Reset the environment to a fresh match."""

    def current_stage(self) -> StageSpec | None:
        """Return the stage awaiting decisions, or ``None`` when terminal."""

    def participants(self) -> tuple[str, ...]:
        """Return all seat/participant identifiers in the match."""

    def legal_actions(
        self,
        actor_id: str,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[ActionCandidate, ...]:
        """Return the legal actions for ``actor_id`` at ``stage``."""

    def apply(self, decisions: Sequence[TurnDecision]) -> tuple[ObservationEvent, ...]:
        """Apply resolved decisions and return newly visible observations."""

    def is_terminal(self) -> bool:
        """Return whether the match has finished."""

    def seat_metrics(self) -> Mapping[str, SeatMatchMetrics]:
        """Return strictly seat-scoped diagnostics for the current match."""


@runtime_checkable
class AgentParticipant(Protocol):
    """An agent that can consume observations and choose an action."""

    participant_id: str

    def observe(self, events: Sequence[ObservationEvent]) -> None:
        """Ingest one or more environment observations."""

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: Mapping[str, object] | None = None,
    ) -> TurnDecision:
        """Choose one action for the current stage."""

    def finish_match(self, seat_metrics: SeatMatchMetrics) -> None:
        """Receive the final seat-scoped result of a match."""
