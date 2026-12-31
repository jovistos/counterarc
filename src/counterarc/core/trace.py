"""Online cognitive traces captured during a match (Layer-1 value models).

The critic, match driver, and payload harvester consume these immutable models
directly instead of re-scraping log strings.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

from .calibration import CalibrationPoint
from .channels import ObservationScope


class PreflightAttemptTrace(BaseModel):
    """One verify-sanitize attempt before a speech draft was committed."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    draft_text: str
    passed: bool
    scorecard: Any | None = None
    sanitized_to: str | None = None
    private_plan: str = ""
    posture_tag: str = ""


class SpeechTurnTrace(BaseModel):
    """Everything the speech pipeline decided on one communication turn."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    step: int
    stage_id: str
    channel_id: str = ""
    scope: ObservationScope = "public"
    discourse_posture: dict[str, Any] = Field(default_factory=dict)
    preflight_attempts: tuple[PreflightAttemptTrace, ...] = ()
    committed_text: str = ""
    sanitized: bool = False
    is_fallback: bool = False
    emitted_commitments: int = 0
    private_plan: str = ""
    winning_posture: str = ""

    @field_validator("discourse_posture", mode="before")
    @classmethod
    def _coerce_mapping(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return dict(value)
        return value


class PlannerTurnTrace(BaseModel):
    """How the frontier planner narrowed the legal actions to the chosen one."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: int
    stage_id: str
    candidates_total: int = 0
    catastrophic_ids: tuple[str, ...] = ()
    dominated_ids: tuple[str, ...] = ()
    surviving_ids: tuple[str, ...] = ()
    selected_action_id: str = ""
    coordinated_action_id: str | None = None
    fallback_used: bool = False
    selected_risk: float = 0.0
    selected_continuation: float = 0.0
    selected_terminal: bool = False
    selected_priority: float = 0.0
    used_llm: bool = False
    frontier_size: int = 0
    focal_entropy: float = 0.0
    public_entropy: float = 0.0
    candidate_summaries: tuple[dict[str, Any], ...] = ()
    leaf_payloads: tuple[dict[str, Any], ...] = ()
    private_plan: str = ""
    action_distribution: dict[str, float] = Field(default_factory=dict)

    @field_validator("action_distribution", mode="before")
    @classmethod
    def _coerce_dist(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): float(v) for k, v in value.items()}
        return value


class EpisodeCognitiveTrace(BaseModel):
    """Compiled per-seat trace for one match."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    seat_id: str
    speech_turns: tuple[SpeechTurnTrace, ...] = ()
    planner_turns: tuple[PlannerTurnTrace, ...] = ()
    self_contradictions: tuple[Any, ...] = ()
    observed_opponent_breaches: tuple[dict[str, Any], ...] = ()
    calibration_points: tuple[CalibrationPoint, ...] = ()
    slot_errors: tuple[str, ...] = ()
    modulation_records: tuple[dict[str, Any], ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _strip_computed_fields(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            data = dict(value)
            data.pop("llm_selector_invocation_rate", None)
            data.pop("mean_frontier_size", None)
            return data
        return value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def llm_selector_invocation_rate(self) -> float:
        if not self.planner_turns:
            return 0.0
        return sum(1 for turn in self.planner_turns if turn.used_llm) / float(
            len(self.planner_turns)
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mean_frontier_size(self) -> float:
        if not self.planner_turns:
            return 0.0
        sizes = [
            int(turn.frontier_size)
            if int(turn.frontier_size) > 0
            else len(turn.surviving_ids)
            for turn in self.planner_turns
        ]
        return sum(sizes) / float(len(sizes))


__all__ = [
    "EpisodeCognitiveTrace",
    "PlannerTurnTrace",
    "PreflightAttemptTrace",
    "SpeechTurnTrace",
]
