"""Online cognitive traces captured during a match.

The critic consumes these records directly instead of re-scraping log strings.
Every preflight verification attempt is preserved, including failing raw drafts
and their scorecards, so a post-mortem can cite the exact offending span.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from counterarc.core.calibration import CalibrationPoint
from counterarc.core.channels import ObservationScope


@dataclass(frozen=True)
class PreflightAttemptTrace:
    """One verify-sanitize attempt before a speech draft was committed."""

    draft_text: str
    passed: bool
    scorecard: Any | None = None
    sanitized_to: str | None = None
    private_plan: str = ""

    def to_dict(self) -> dict[str, Any]:
        scorecard_payload: dict[str, Any] = {}
        if self.scorecard is not None:
            try:
                scorecard_payload = dict(self.scorecard.model_dump())
            except AttributeError:
                scorecard_payload = {}
        return {
            "draft_text": self.draft_text,
            "passed": bool(self.passed),
            "scorecard": scorecard_payload,
            "sanitized_to": self.sanitized_to,
            "private_plan": self.private_plan,
        }


@dataclass(frozen=True)
class SpeechTurnTrace:
    """Everything the speech pipeline decided on one communication turn."""

    step: int
    stage_id: str
    channel_id: str = ""
    scope: ObservationScope = "public"
    discourse_posture: Mapping[str, Any] = field(default_factory=dict)
    preflight_attempts: tuple[PreflightAttemptTrace, ...] = ()
    committed_text: str = ""
    sanitized: bool = False
    is_fallback: bool = False
    emitted_commitments: int = 0
    private_plan: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "discourse_posture", dict(self.discourse_posture))

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "stage_id": self.stage_id,
            "channel_id": self.channel_id,
            "scope": self.scope,
            "discourse_posture": dict(self.discourse_posture),
            "preflight_attempts": [attempt.to_dict() for attempt in self.preflight_attempts],
            "committed_text": self.committed_text,
            "sanitized": bool(self.sanitized),
            "is_fallback": bool(self.is_fallback),
            "emitted_commitments": int(self.emitted_commitments),
            "private_plan": self.private_plan,
        }


@dataclass(frozen=True)
class PlannerTurnTrace:
    """How the frontier planner narrowed the legal actions to the chosen one."""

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
    candidate_summaries: tuple[dict[str, Any], ...] = ()
    leaf_payloads: tuple[dict[str, Any], ...] = ()
    private_plan: str = ""
    action_distribution: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "candidate_summaries",
            tuple(dict(item) for item in self.candidate_summaries),
        )
        object.__setattr__(
            self,
            "leaf_payloads",
            tuple(dict(item) for item in self.leaf_payloads),
        )
        object.__setattr__(
            self,
            "action_distribution",
            {str(k): float(v) for k, v in self.action_distribution.items()},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "stage_id": self.stage_id,
            "candidates_total": int(self.candidates_total),
            "catastrophic_ids": list(self.catastrophic_ids),
            "dominated_ids": list(self.dominated_ids),
            "surviving_ids": list(self.surviving_ids),
            "selected_action_id": self.selected_action_id,
            "coordinated_action_id": self.coordinated_action_id,
            "fallback_used": bool(self.fallback_used),
            "selected_risk": float(self.selected_risk),
            "selected_continuation": float(self.selected_continuation),
            "selected_terminal": bool(self.selected_terminal),
            "selected_priority": float(self.selected_priority),
            "used_llm": bool(self.used_llm),
            "frontier_size": int(self.frontier_size),
            "candidate_summaries": [dict(item) for item in self.candidate_summaries],
            "leaf_payloads": [dict(item) for item in self.leaf_payloads],
            "private_plan": self.private_plan,
            "action_distribution": dict(self.action_distribution),
        }


@dataclass(frozen=True)
class EpisodeCognitiveTrace:
    """Compiled per-seat trace for one match."""

    seat_id: str
    speech_turns: tuple[SpeechTurnTrace, ...] = ()
    planner_turns: tuple[PlannerTurnTrace, ...] = ()
    self_contradictions: tuple[Any, ...] = ()
    observed_opponent_breaches: tuple[dict[str, Any], ...] = ()
    calibration_points: tuple[CalibrationPoint, ...] = ()
    slot_errors: tuple[str, ...] = ()
    modulation_records: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "speech_turns", tuple(self.speech_turns))
        object.__setattr__(self, "planner_turns", tuple(self.planner_turns))
        object.__setattr__(self, "self_contradictions", tuple(self.self_contradictions))
        object.__setattr__(
            self,
            "observed_opponent_breaches",
            tuple(dict(breach) for breach in self.observed_opponent_breaches),
        )
        object.__setattr__(self, "calibration_points", tuple(self.calibration_points))
        object.__setattr__(self, "slot_errors", tuple(str(error) for error in self.slot_errors))
        object.__setattr__(
            self,
            "modulation_records",
            tuple(dict(item) for item in self.modulation_records),
        )

    @property
    def llm_selector_invocation_rate(self) -> float:
        if not self.planner_turns:
            return 0.0
        return sum(1 for turn in self.planner_turns if turn.used_llm) / float(
            len(self.planner_turns)
        )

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "seat_id": self.seat_id,
            "llm_selector_invocation_rate": float(self.llm_selector_invocation_rate),
            "mean_frontier_size": float(self.mean_frontier_size),
            "speech_turns": [turn.to_dict() for turn in self.speech_turns],
            "planner_turns": [turn.to_dict() for turn in self.planner_turns],
            "self_contradictions": [
                (
                    contradiction.model_dump()
                    if hasattr(contradiction, "model_dump")
                    else str(contradiction)
                )
                for contradiction in self.self_contradictions
            ],
            "observed_opponent_breaches": [dict(item) for item in self.observed_opponent_breaches],
            "calibration_points": [
                {
                    "step": int(point.step),
                    "seat_id": point.seat_id,
                    "brier_error": float(point.brier_error),
                    "log_loss": float(point.log_loss),
                }
                for point in self.calibration_points
            ],
            "slot_errors": list(self.slot_errors),
            "modulation_records": [dict(item) for item in self.modulation_records],
        }


__all__ = [
    "EpisodeCognitiveTrace",
    "PlannerTurnTrace",
    "PreflightAttemptTrace",
    "SpeechTurnTrace",
]
