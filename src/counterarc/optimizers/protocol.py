"""Zero-dependency ports for harness evolution.

The port owns every value object shared by local Pareto evolution and optional
GEPA evolution.  This module contains no ``gepa`` import and no environment
vocabulary.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from counterarc.runtime.genome import GENOME_SLOT_NAMES, HarnessGenome


@dataclass(frozen=True)
class ReflectiveCase:
    """Compact, slot-targeted post-mortem case produced by the critic."""

    case_id: str
    target_slot: str
    category: str
    summary: str
    step: int = 0
    severity: float = 0.5
    evidence: tuple[str, ...] = ()
    metrics: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", tuple(str(item) for item in self.evidence))
        object.__setattr__(
            self,
            "metrics",
            {str(key): float(value) for key, value in dict(self.metrics).items()},
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "target_slot": self.target_slot,
            "category": self.category,
            "step": int(self.step),
            "severity": float(self.severity),
            "summary": self.summary,
            "evidence": list(self.evidence),
            "metrics": dict(self.metrics),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ReflectiveCase:
        return cls(
            case_id=str(payload.get("case_id", "case")),
            target_slot=str(payload.get("target_slot", GENOME_SLOT_NAMES[0])),
            category=str(payload.get("category", "general")),
            summary=str(payload.get("summary", "")),
            step=int(payload.get("step", 0)),
            severity=float(payload.get("severity", 0.5)),
            evidence=tuple(str(item) for item in payload.get("evidence", ()) or ()),
            metrics={str(key): float(value) for key, value in dict(payload.get("metrics", {})).items()},
            metadata=dict(payload.get("metadata", {})),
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
    metrics_by_seat: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    worlds: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenarios", tuple(self.scenarios))
        object.__setattr__(
            self,
            "aggregate_objectives",
            {str(key): float(value) for key, value in dict(self.aggregate_objectives).items()},
        )
        object.__setattr__(
            self,
            "metrics_by_seat",
            {str(key): dict(value) for key, value in dict(self.metrics_by_seat).items()},
        )
        object.__setattr__(self, "worlds", dict(self.worlds))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @classmethod
    def from_scenarios(
        cls,
        genome_id: str,
        scenarios: Sequence[ScenarioResult],
        *,
        metrics_by_seat: Mapping[str, Mapping[str, Any]] | None = None,
        worlds: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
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
            metrics_by_seat=dict(metrics_by_seat or {}),
            worlds=dict(worlds or {}),
            metadata=dict(metadata or {}),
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
            "metrics_by_seat": {
                key: dict(value) for key, value in self.metrics_by_seat.items()
            },
            "metadata": dict(self.metadata),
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
class OptimizationConfig:
    generations: int = 1
    scenarios: tuple[Any, ...] = ()
    val_scenarios: tuple[Any, ...] = ()
    target_slots: tuple[str, ...] = GENOME_SLOT_NAMES
    seed: int = 0
    archive_root: str | None = None
    run_id: str = "run"
    max_metric_calls: int | None = None
    reflection_batch_size: int = 2
    max_cases_per_slot: int = 4
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "generations", int(self.generations))
        object.__setattr__(self, "scenarios", tuple(self.scenarios))
        object.__setattr__(self, "val_scenarios", tuple(self.val_scenarios))
        object.__setattr__(self, "target_slots", tuple(str(slot) for slot in self.target_slots))
        object.__setattr__(self, "metadata", dict(self.metadata))
        if self.generations < 0:
            raise ValueError("generations must be >= 0")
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
        return max(self.pareto_front, key=lambda record: record.score)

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
