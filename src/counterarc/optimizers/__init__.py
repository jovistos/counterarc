"""Evolution ports and isolated backends."""

from __future__ import annotations

from .local_pareto import LocalParetoBackend, pareto_front
from .protocol import (
    BatchEvalResult,
    CandidateRecord,
    EvaluationFn,
    EvolutionBackend,
    FeasibilityReport,
    GenomeProposer,
    OptimizationConfig,
    OptimizationResult,
    ProposalBatch,
    ReflectiveCase,
    ScenarioResult,
    evaluate_batch_feasibility,
)

__all__ = [
    "BatchEvalResult",
    "CandidateRecord",
    "EvaluationFn",
    "EvolutionBackend",
    "FeasibilityReport",
    "GenomeProposer",
    "LocalParetoBackend",
    "OptimizationConfig",
    "OptimizationResult",
    "ProposalBatch",
    "ReflectiveCase",
    "ScenarioResult",
    "GepaEvolutionBackend",
    "evaluate_batch_feasibility",
    "pareto_front",
]


from typing import Any


def __getattr__(name: str) -> Any:
    if name == "GepaEvolutionBackend":
        from .gepa_backend import GepaEvolutionBackend

        return GepaEvolutionBackend
    raise AttributeError(name)
