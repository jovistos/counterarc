"""Zero-dependency ports for harness evolution.

The port owns every value object shared by local Pareto evolution and optional
GEPA evolution.  This module contains no ``gepa`` import and no environment
vocabulary.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from counterarc.core.genome_schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    HarnessGenome,
    ReflectiveCase,
)


@dataclass(frozen=True)
class ScenarioResult:
    """One scenario's score, multi-objective vector, and reflective trace."""

    scenario_id: str
    score: float
    objectives: Mapping[str, float] = field(default_factory=dict)
    reflective_cases: tuple[ReflectiveCase, ...] = ()
    trajectory: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "objectives",
            {str(key): float(value) for key, value in dict(self.objectives).items()},
        )
        object.__setattr__(self, "trajectory", dict(self.trajectory))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "score": float(self.score),
            "objectives": dict(self.objectives),
            "reflective_cases": [case.to_dict() for case in self.reflective_cases],
            "trajectory": dict(self.trajectory),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BatchEvalResult:
    """Candidate evaluation over a batch of scenarios/presets."""

    genome_id: str
    scenarios: tuple[ScenarioResult, ...]
    aggregate_objectives: Mapping[str, float] = field(default_factory=dict)
    primary_score: float = 0.0
    metrics_by_faction: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    worlds: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    compute_usage: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenarios", tuple(self.scenarios))
        object.__setattr__(
            self,
            "aggregate_objectives",
            {str(key): float(value) for key, value in dict(self.aggregate_objectives).items()},
        )
        object.__setattr__(
            self,
            "metrics_by_faction",
            {str(key): dict(value) for key, value in dict(self.metrics_by_faction).items()},
        )
        object.__setattr__(self, "worlds", dict(self.worlds))
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(self, "compute_usage", dict(self.compute_usage))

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
            metrics_by_faction=dict(metrics_by_faction or {}),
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

    def as_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "primary_score": float(self.primary_score),
            "aggregate_objectives": dict(self.aggregate_objectives),
            "scenarios": [scenario.to_dict() for scenario in self.scenarios],
            "metrics_by_faction": {
                key: dict(value) for key, value in self.metrics_by_faction.items()
            },
            "metadata": dict(self.metadata),
            "compute_usage": dict(self.compute_usage),
        }


@dataclass(frozen=True)
class CandidateRecord:
    """One evaluated genome in an evolution run."""

    candidate_id: str
    genome: HarnessGenome
    objective_scores: Mapping[str, float]
    score: float = 0.0
    generation: int = 0
    parent_ids: tuple[str, ...] = ()
    archive_ref: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "objective_scores",
            {str(key): float(value) for key, value in dict(self.objective_scores).items()},
        )
        object.__setattr__(self, "parent_ids", tuple(str(item) for item in self.parent_ids))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "genome_id": self.genome.genome_id,
            "generation": int(self.generation),
            "parent_ids": list(self.parent_ids),
            "score": float(self.score),
            "objective_scores": dict(self.objective_scores),
            "archive_ref": self.archive_ref,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class FeasibilityReport:
    """Hard constraint-violation summary for Deb's feasibility selection."""

    feasible: bool = True
    total_violation: float = 0.0
    violations: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "violations",
            {str(k): float(v) for k, v in dict(self.violations).items()},
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "feasible": bool(self.feasible),
            "total_violation": float(self.total_violation),
            "violations": dict(self.violations),
        }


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
            1.0 - min(total_speeches, total_sanitizations + total_speech_fallbacks) / float(total_speeches),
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


@dataclass(frozen=True)
class OptimizationConfig:
    generations: int = 1
    scenarios: tuple[Any, ...] = ()
    val_scenarios: tuple[Any, ...] = ()
    report_scenarios: tuple[Any, ...] = ()
    target_slots: tuple[str, ...] = DEFAULT_COGNITIVE_SCHEMA.slot_names()
    seed: int = 0
    archive_root: str | None = None
    run_id: str = "run"
    max_metric_calls: int | None = None
    reflection_batch_size: int = 2
    max_cases_per_slot: int = 4
    concurrency: int = 1
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "generations", int(self.generations))
        object.__setattr__(self, "scenarios", tuple(self.scenarios))
        object.__setattr__(self, "val_scenarios", tuple(self.val_scenarios))
        object.__setattr__(self, "report_scenarios", tuple(self.report_scenarios))
        object.__setattr__(self, "target_slots", tuple(str(slot) for slot in self.target_slots))
        object.__setattr__(self, "metadata", dict(self.metadata))
        if self.generations < 0:
            raise ValueError("generations must be >= 0")
        if int(self.concurrency) < 1:
            raise ValueError("concurrency must be >= 1")
        object.__setattr__(self, "concurrency", int(self.concurrency))
        if self.max_metric_calls is not None and self.max_metric_calls < 1:
            raise ValueError("max_metric_calls must be >= 1")


@dataclass(frozen=True)
class OptimizationResult:
    initial_genome: HarnessGenome
    pareto_front: tuple[CandidateRecord, ...]
    history: tuple[CandidateRecord, ...]
    generations_completed: int
    archive_root: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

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

    def as_dict(self) -> dict[str, Any]:
        return {
            "initial_genome_id": self.initial_genome.genome_id,
            "generations_completed": self.generations_completed,
            "archive_root": self.archive_root,
            "pareto_front": [record.as_dict() for record in self.pareto_front],
            "history": [record.as_dict() for record in self.history],
            "metadata": dict(self.metadata),
        }


EvaluationFn = Callable[[HarnessGenome, Sequence[Any]], BatchEvalResult]


@runtime_checkable
class EvolutionBackend(Protocol):
    """Backend protocol consumed by the CLI and benchmark harnesses."""

    def optimize(
        self,
        initial_genome: HarnessGenome,
        evaluate: EvaluationFn,
        *,
        config: OptimizationConfig,
    ) -> OptimizationResult: ...


@runtime_checkable
class ArchiveProposer(Protocol):
    """Proposer protocol used by the local Pareto loop."""

    def propose(
        self,
        *,
        genome: HarnessGenome,
        cases: Sequence[ReflectiveCase],
        target_slots: Sequence[str],
        generation: int = 0,
    ) -> Mapping[str, str]: ...


__all__ = [
    "ArchiveProposer",
    "BatchEvalResult",
    "CandidateRecord",
    "EvaluationFn",
    "EvolutionBackend",
    "OptimizationConfig",
    "OptimizationResult",
    "ReflectiveCase",
    "ScenarioResult",
]
