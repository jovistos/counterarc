"""Evolution ports and isolated backends."""

from __future__ import annotations

from .local_pareto import LocalParetoBackend, pareto_front
from .protocol import (
    ArchiveProposer,
    BatchEvalResult,
    CandidateRecord,
    EvaluationFn,
    EvolutionBackend,
    OptimizationConfig,
    OptimizationResult,
    ReflectiveCase,
    ScenarioResult,
)

__all__ = [
    "ArchiveProposer",
    "BatchEvalResult",
    "CandidateRecord",
    "EvaluationFn",
    "EvolutionBackend",
    "LocalParetoBackend",
    "OptimizationConfig",
    "OptimizationResult",
    "ReflectiveCase",
    "ScenarioResult",
    "GepaEvolutionBackend",
    "pareto_front",
]


def __getattr__(name: str):
    if name == "GepaEvolutionBackend":
        from .gepa_backend import GepaEvolutionBackend

        return GepaEvolutionBackend
    raise AttributeError(name)
