"""Declarative environment package contracts.

A plugin package supplies an episode factory, preset loaders, opponent
builders, objective extraction, diagnostic rules, and communication capability.
The suite owns the runtime league, critique, and archive machinery; packages
stay free of runtime and league imports.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from counterarc.core.epistemic_ir import GroupSpaceMode
from counterarc.core.genome_schema import HarnessGenome, ReflectiveCase
from counterarc.core.ports import EpisodeEnv, EpistemicParticipant
from counterarc.core.topology import SeatId
from counterarc.league.runner import DealEvaluationResult


@dataclass(frozen=True)
class OpponentBuildContext:
    """Environment-independent build context passed to an opponent builder."""

    seed: int = 0
    client: Any | None = None
    embedder: Any | None = None
    genome: HarnessGenome | None = None
    group_space_mode: GroupSpaceMode = "off"
    best_of_n: int = 1
    use_llm_for_actions: bool = True
    participant_factory: (
        Callable[[EpisodeEnv, SeatId, OpponentBuildContext], EpistemicParticipant] | None
    ) = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class OpponentSpec:
    """One named opponent available to cross-play and PSRO."""

    name: str
    description: str
    builder: Callable[[EpisodeEnv, SeatId, OpponentBuildContext], EpistemicParticipant]
    requires_llm: bool = False


@dataclass(frozen=True)
class DiagnosticRule:
    """Plugin-supplied post-mortem rule over a completed deal evaluation."""

    rule_id: str
    evaluate: Callable[[DealEvaluationResult], Sequence[ReflectiveCase]]


@dataclass(frozen=True)
class EnvironmentPackage:
    """Complete plugin package consumed by the benchmark suite and CLI."""

    name: str
    description: str
    domain_brief: str
    env_factory: Callable[[Mapping[str, Any], int], EpisodeEnv]
    load_presets: Callable[[str, int | None, int], list[dict[str, Any]]]
    default_presets: Callable[[int, int], list[dict[str, Any]]]
    opponents: Mapping[str, OpponentSpec]
    default_opponent: str
    psro_anchor_opponents: tuple[str, ...]
    extract_objectives: Callable[[DealEvaluationResult], tuple[float, dict[str, float]]]
    diagnostic_rules: tuple[DiagnosticRule, ...] = ()
    supports_communication: Callable[[Sequence[Mapping[str, Any]]], bool] = lambda _: True
    default_group_space_mode: GroupSpaceMode = "off"
    exact_nash_conv: Callable[..., Mapping[str, Any]] | None = None


__all__ = [
    "DealEvaluationResult",
    "DiagnosticRule",
    "EnvironmentPackage",
    "OpponentBuildContext",
    "OpponentSpec",
]
