"""Zero-dependency ports and Pydantic v2 models for harness evolution.

Owns every value object shared by local Pareto evolution and optional GEPA
evolution. This module contains no ``gepa`` import and no environment vocabulary.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from counterarc.core.genome import HarnessGenome, ReflectiveCase
from counterarc.core.ports import GenomeProposer, ProposalBatch


class ScenarioResult(BaseModel):
    """One scenario's score, multi-objective vector, and reflective trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    score: float
    objectives: dict[str, float] = Field(default_factory=dict)
    reflective_cases: tuple[ReflectiveCase, ...] = ()
    trajectory: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("objectives", mode="before")
    @classmethod
    def _coerce_objectives(cls, value: Any) -> dict[str, float]:
        if isinstance(value, Mapping):
            return {str(k): float(v) for k, v in value.items()}
        return {}

    @field_validator("trajectory", "metadata", mode="before")
    @classmethod
    def _coerce_dict(cls, value: Any) -> dict[str, Any]:
        if isinstance(value, Mapping):
            return dict(value)
        return {}


class BatchEvalResult(BaseModel):
    """Candidate evaluation over a batch of scenarios/presets."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", arbitrary_types_allowed=True
    )

    genome_id: str
    scenarios: tuple[ScenarioResult, ...]
    aggregate_objectives: dict[str, float] = Field(default_factory=dict)
    primary_score: float = 0.0
    metrics_by_faction: dict[str, dict[str, Any]] = Field(default_factory=dict)
    worlds: dict[str, Any] = Field(default_factory=dict, exclude=True)
    metadata: dict[str, Any] = Field(default_factory=dict)
    compute_usage: dict[str, Any] = Field(default_factory=dict)

    @field_validator("aggregate_objectives", mode="before")
    @classmethod
    def _coerce_agg_obj(cls, value: Any) -> dict[str, float]:
        if isinstance(value, Mapping):
            return {str(k): float(v) for k, v in value.items()}
        return {}

    @field_validator("metrics_by_faction", mode="before")
    @classmethod
    def _coerce_faction_metrics(cls, value: Any) -> dict[str, dict[str, Any]]:
        if isinstance(value, Mapping):
            return {str(k): dict(v) for k, v in value.items()}
        return {}

    @field_validator("worlds", "metadata", "compute_usage", mode="before")
    @classmethod
    def _coerce_mapping(cls, value: Any) -> dict[str, Any]:
        if isinstance(value, Mapping):
            return dict(value)
        return {}

    @classmethod
    def from_scenarios(
        cls,
        genome_id: str,
        scenarios: Sequence[ScenarioResult],
        *,
        metrics_by_faction: Mapping[str, Mapping[str, Any]] | None = None,
        worlds: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        compute_usage: Mapping[str, Any] | None = None,
    ) -> BatchEvalResult:
        clean = tuple(scenarios)
        if not clean:
            raise ValueError("BatchEvalResult requires at least one scenario")
        objectives: dict[str, list[float]] = {}
        for scenario in clean:
            for key, value in scenario.objectives.items():
                objectives.setdefault(key, []).append(float(value))
        aggregate = {
            key: sum(values) / len(values) for key, values in objectives.items()
        }
        return cls(
            genome_id=str(genome_id),
            scenarios=clean,
            aggregate_objectives=aggregate,
            primary_score=sum(float(scenario.score) for scenario in clean) / len(clean),
            metrics_by_faction={
                str(k): dict(v) for k, v in (metrics_by_faction or {}).items()
            },
            worlds=dict(worlds or {}),
            metadata=dict(metadata or {}),
            compute_usage=dict(compute_usage or {}),
        )

    @property
    def objective_names(self) -> tuple[str, ...]:
        names: set[str] = set(self.aggregate_objectives)
        for scenario in self.scenarios:
            names.update(scenario.objectives)
        return tuple(sorted(names))

    @property
    def reflective_cases(self) -> tuple[ReflectiveCase, ...]:
        cases: list[ReflectiveCase] = []
        for scenario in self.scenarios:
            cases.extend(scenario.reflective_cases)
        return tuple(cases)


class CandidateRecord(BaseModel):
    """One evaluated genome in an evolution run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    genome: HarnessGenome = Field(exclude=True)
    objective_scores: dict[str, float]
    score: float = 0.0
    generation: int = 0
    parent_ids: tuple[str, ...] = ()
    archive_ref: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("objective_scores", mode="before")
    @classmethod
    def _coerce_scores(cls, value: Any) -> dict[str, float]:
        if isinstance(value, Mapping):
            return {str(k): float(v) for k, v in value.items()}
        return {}

    @field_validator("parent_ids", mode="before")
    @classmethod
    def _coerce_parents(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        return tuple(str(item) for item in value)

    @field_validator("metadata", mode="before")
    @classmethod
    def _coerce_meta(cls, value: Any) -> dict[str, Any]:
        if isinstance(value, Mapping):
            return dict(value)
        return {}

    @computed_field  # type: ignore[prop-decorator]
    @property
    def genome_id(self) -> str:
        return self.genome.genome_id


class FeasibilityReport(BaseModel):
    """Hard constraint-violation summary for Deb's feasibility selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feasible: bool = True
    total_violation: float = 0.0
    violations: dict[str, float] = Field(default_factory=dict)

    @field_validator("violations", mode="before")
    @classmethod
    def _coerce_violations(cls, value: Any) -> dict[str, float]:
        if isinstance(value, Mapping):
            return {str(k): float(v) for k, v in value.items()}
        return {}


def evaluate_batch_feasibility(
    result: BatchEvalResult,
    *,
    min_clean_speech_rate: float = 0.90,
    max_speech_fallback_rate: float = 0.10,
    max_reasoning_fallback_rate: float = 0.05,
    require_anti_cipher: bool = True,
    allow_stub_speech_fallback: bool = False,
) -> FeasibilityReport:
    """Evaluate hard feasibility gates on a BatchEvalResult."""
    violations: dict[str, float] = {}
    meta = dict(result.metadata)
    if require_anti_cipher and meta.get("anti_cipher_passed") is False:
        violations["anti_cipher_failed"] = 1.0
    if require_anti_cipher and meta.get("anti_cipher_tier_b_passed") is False:
        violations["anti_cipher_tier_b_failed"] = 1.0
    if any(bool(s.metadata.get("calibration_missing")) for s in result.scenarios):
        violations["calibration_missing"] = 1.0

    total_speeches = 0
    total_sanitizations = 0
    total_speech_fallbacks = 0
    total_reasoning_fallbacks = 0
    total_actions = 0
    for agg in result.metrics_by_faction.values():
        counters = dict(agg.get("counters", {}))
        total_speeches += int(counters.get("speeches", 0))
        total_sanitizations += int(counters.get("verification_sanitizations", 0))
        total_speech_fallbacks += int(counters.get("speech_fallbacks", 0))
        total_reasoning_fallbacks += int(counters.get("reasoning_fallbacks", 0))
        total_actions += max(1, int(counters.get("actions", 0)))

    if total_speeches > 0 and not allow_stub_speech_fallback:
        fallback_rate = total_speech_fallbacks / float(total_speeches)
        if fallback_rate > max_speech_fallback_rate:
            violations["speech_fallback_rate"] = round(
                fallback_rate - max_speech_fallback_rate, 6
            )
        clean_rate = max(
            0.0,
            1.0
            - min(total_speeches, total_sanitizations + total_speech_fallbacks)
            / float(total_speeches),
        )
        if clean_rate < min_clean_speech_rate:
            violations["clean_speech_rate"] = round(
                min_clean_speech_rate - clean_rate, 6
            )

    if total_actions > 0 and total_reasoning_fallbacks > 0:
        reason_rate = total_reasoning_fallbacks / float(total_actions)
        if reason_rate > max_reasoning_fallback_rate:
            violations["reasoning_fallback_rate"] = round(
                reason_rate - max_reasoning_fallback_rate, 6
            )

    total_violation = sum(violations.values())
    return FeasibilityReport(
        feasible=not violations,
        total_violation=round(total_violation, 6),
        violations=violations,
    )


class OptimizationConfig(BaseModel):
    """Configuration for a multi-generation evolution run."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", arbitrary_types_allowed=True
    )

    generations: int = 1
    scenarios: tuple[Any, ...] = ()
    val_scenarios: tuple[Any, ...] = ()
    report_scenarios: tuple[Any, ...] = ()
    target_slots: tuple[str, ...] = ()
    seed: int = 0
    archive_root: str | None = None
    run_id: str = "run"
    max_metric_calls: int | None = None
    reflection_batch_size: int = 2
    max_cases_per_slot: int = 4
    concurrency: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("scenarios", "val_scenarios", "report_scenarios", mode="before")
    @classmethod
    def _coerce_tuple(cls, value: Any) -> tuple[Any, ...]:
        if value is None:
            return ()
        return tuple(value)

    @field_validator("target_slots", mode="before")
    @classmethod
    def _coerce_slots(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        return tuple(str(slot) for slot in value)

    @field_validator("metadata", mode="before")
    @classmethod
    def _coerce_metadata(cls, value: Any) -> dict[str, Any]:
        if isinstance(value, Mapping):
            return dict(value)
        return {}

    @model_validator(mode="after")
    def _check_bounds(self) -> OptimizationConfig:
        if self.generations < 0:
            raise ValueError("generations must be >= 0")
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.max_metric_calls is not None and self.max_metric_calls < 1:
            raise ValueError("max_metric_calls must be >= 1")
        return self


class OptimizationResult(BaseModel):
    """Completed evolution run summary with Pareto front and history."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    initial_genome: HarnessGenome
    pareto_front: tuple[CandidateRecord, ...]
    history: tuple[CandidateRecord, ...]
    generations_completed: int
    archive_root: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("metadata", mode="before")
    @classmethod
    def _coerce_metadata(cls, value: Any) -> dict[str, Any]:
        if isinstance(value, Mapping):
            return dict(value)
        return {}

    @property
    def best(self) -> CandidateRecord:
        if not self.pareto_front:
            raise ValueError("optimization produced no Pareto candidates")
        feasible = [
            record
            for record in self.pareto_front
            if bool(record.metadata.get("feasible", True))
        ]
        if feasible:
            return max(
                feasible,
                key=lambda record: (
                    round(float(record.score), 9),
                    round(float(record.metadata.get("train_score", record.score)), 9),
                    round(sum(float(v) for v in record.objective_scores.values()), 9),
                    int(record.generation),
                ),
            )
        return min(
            self.pareto_front,
            key=lambda record: (
                float(
                    dict(record.metadata.get("feasibility", {})).get(
                        "total_violation", 0.0
                    )
                ),
                -float(record.score),
            ),
        )

    @property
    def champion(self) -> HarnessGenome:
        return self.best.genome


EvaluationFn = Callable[[HarnessGenome, Sequence[Any]], BatchEvalResult]


@runtime_checkable
class EvolutionBackend(Protocol):
    """Backend protocol consumed by the CLI and benchmark workflows."""

    def optimize(
        self,
        initial_genome: HarnessGenome,
        evaluate: EvaluationFn,
        *,
        config: OptimizationConfig,
    ) -> OptimizationResult: ...


__all__ = [
    "BatchEvalResult",
    "CandidateRecord",
    "EvaluationFn",
    "EvolutionBackend",
    "FeasibilityReport",
    "GenomeProposer",
    "OptimizationConfig",
    "OptimizationResult",
    "ProposalBatch",
    "ReflectiveCase",
    "ScenarioResult",
    "evaluate_batch_feasibility",
]
