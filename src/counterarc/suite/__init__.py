"""Unified environment package, registry, executor, and benchmark harness."""

from __future__ import annotations

from .executor import ParallelBatchResult, ParallelMatchExecutor
from .harness import BenchmarkSuite
from .package import (
    DiagnosticRule,
    EnvironmentPackage,
    OpponentBuildContext,
    OpponentSpec,
)
from .registry import PluginRegistry, default_registry

__all__ = [
    "BenchmarkSuite",
    "DiagnosticRule",
    "EnvironmentPackage",
    "OpponentBuildContext",
    "OpponentSpec",
    "ParallelBatchResult",
    "ParallelMatchExecutor",
    "PluginRegistry",
    "default_registry",
]
