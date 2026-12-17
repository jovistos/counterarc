"""CounterArc core ports, types, LLM plumbing, and sandboxing."""

from __future__ import annotations

from .env_protocol import AgentParticipant, MultiAgentEnvPlugin
from .llm_client import LLMClient, build_llm_client
from .match import MatchRecord, drive_match, event_visible_to, observations_for_seat, stage_summary
from .sandbox import (
    SandboxedSlotRunner,
    SandboxExecutionError,
    SandboxTimeoutError,
    SandboxValidation,
    SandboxValidator,
    SandboxViolation,
)
from .types import (
    ActionCandidate,
    ObservationEvent,
    SeatMatchMetrics,
    StageKind,
    StageSpec,
    TurnDecision,
)

__all__ = [
    "ActionCandidate",
    "AgentParticipant",
    "LLMClient",
    "MatchRecord",
    "MultiAgentEnvPlugin",
    "ObservationEvent",
    "SandboxExecutionError",
    "SandboxTimeoutError",
    "SandboxValidation",
    "SandboxValidator",
    "SandboxViolation",
    "SandboxedSlotRunner",
    "SeatMatchMetrics",
    "StageKind",
    "StageSpec",
    "TurnDecision",
    "build_llm_client",
    "drive_match",
    "event_visible_to",
    "observations_for_seat",
    "stage_summary",
]
