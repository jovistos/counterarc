"""CounterArc: a domain-general epistemic agent harness built above canonarc."""

from __future__ import annotations

from .archive import MetaHarnessProposer, TraceArchive
from .core import (
    ActionCandidate,
    ActionObservationSpec,
    AgentParticipant,
    BeliefView,
    LLMClient,
    MultiAgentEnvPlugin,
    ObservationEvent,
    SandboxedSlotRunner,
    SeatMatchMetrics,
    StageSpec,
    TurnDecision,
)
from .core.sandbox import SandboxValidator
from .critic import EpistemicCritic
from .league import (
    DuplicateMatchRunner,
    ExploitabilityEvaluator,
    FrozenListenerGate,
    PSROLeague,
)
from .optimizers import (
    BatchEvalResult,
    LocalParetoBackend,
    OptimizationConfig,
    OptimizationResult,
    ReflectiveCase,
    ScenarioResult,
)
from .runtime.agent import CounterArcAgent, SpeechOutcome
from .runtime.belief_tracker import ActionObservation, HeterogeneousBeliefTracker
from .runtime.coordinator import CommonKnowledgeCoordinator, CoordinationPlan
from .runtime.genome import GEN0_GENOME, HarnessGenome
from .runtime.persuasion import CrediblePersuasionFramer, GoalOption, PersuasionBrief
from .runtime.speculative_planner import (
    PlannedAction,
    PlanningResult,
    SpeculativeSignalingPlanner,
)

__all__ = [
    "ActionCandidate",
    "ActionObservationSpec",
    "ActionObservation",
    "AgentParticipant",
    "BatchEvalResult",
    "BeliefView",
    "CommonKnowledgeCoordinator",
    "CoordinationPlan",
    "CounterArcAgent",
    "CrediblePersuasionFramer",
    "DuplicateMatchRunner",
    "EpistemicCritic",
    "ExploitabilityEvaluator",
    "FrozenListenerGate",
    "GEN0_GENOME",
    "GoalOption",
    "HarnessGenome",
    "HeterogeneousBeliefTracker",
    "LLMClient",
    "LocalParetoBackend",
    "MetaHarnessProposer",
    "MultiAgentEnvPlugin",
    "ObservationEvent",
    "OptimizationConfig",
    "OptimizationResult",
    "PSROLeague",
    "PersuasionBrief",
    "PlannedAction",
    "PlanningResult",
    "ReflectiveCase",
    "SandboxValidator",
    "SandboxedSlotRunner",
    "ScenarioResult",
    "SeatMatchMetrics",
    "SpeechOutcome",
    "SpeculativeSignalingPlanner",
    "StageSpec",
    "TraceArchive",
    "TurnDecision",
]
