"""Unified environment package, registry, evaluator, workflows, and report gates."""

from __future__ import annotations

from counterarc.runtime.schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GEN0_GENOME,
    GENOME_SLOT_NAMES,
    HARNESS_ARCHITECTURE_OVERVIEW,
)

from .ablation import SlotAblationRunner
from .evaluator import (
    DealSummary,
    MatchEvaluator,
    ParallelBatchResult,
    ParallelMatchExecutor,
)
from .evolution import EvolutionWorkflow, SuiteRuntimeOptions, load_genome
from .harvester import HarvestedPayloads, PayloadHarvester
from .package import (
    DiagnosticRule,
    EnvironmentPackage,
    OpponentBuildContext,
    OpponentSpec,
)
from .psro import PSROCoordinator
from .registry import PluginRegistry, default_registry
from .report import (
    AblationReport,
    CrossplayReport,
    EvolutionReport,
    ExploitabilityReport,
    NashConvReport,
    PSROReport,
    RunReport,
)

__all__ = [
    "AblationReport",
    "CrossplayReport",
    "DEFAULT_COGNITIVE_SCHEMA",
    "DealSummary",
    "DiagnosticRule",
    "EnvironmentPackage",
    "EvolutionReport",
    "EvolutionWorkflow",
    "ExploitabilityReport",
    "GEN0_GENOME",
    "GENOME_SLOT_NAMES",
    "HARNESS_ARCHITECTURE_OVERVIEW",
    "HarvestedPayloads",
    "MatchEvaluator",
    "NashConvReport",
    "OpponentBuildContext",
    "OpponentSpec",
    "PSROCoordinator",
    "PSROReport",
    "ParallelBatchResult",
    "ParallelMatchExecutor",
    "PayloadHarvester",
    "PluginRegistry",
    "RunReport",
    "SlotAblationRunner",
    "SuiteRuntimeOptions",
    "default_registry",
    "load_genome",
]
