"""Reflection-free structural ports for environments, participants, and proposers.

Every hook the match driver, runtime, and evolution loop need is declared
explicitly on a protocol.  There are no ``getattr`` fallbacks, signature probes,
or optional-method tunnels: implementing the protocol is the entire contract.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from .channels import SeatOutcome, StageSpec, TurnDecision
from .epistemic_ir import (
    ActionCandidate,
    BeliefUpdateOp,
    BeliefView,
    EpistemicSeed,
    GoalOption,
    HindsightTarget,
    ObservationEvent,
)
from .genome import HarnessGenome, ReflectiveCase
from .telemetry import AgentTelemetry
from .topology import GameTopology, SeatId
from .trace import EpisodeCognitiveTrace


@runtime_checkable
class DraftSanitizer(Protocol):
    """Deterministic repair hook invoked on a failed verified draft."""

    def __call__(self, context: Any, draft_text: str, scorecard: Any, /) -> str: ...

    def sanitize_unconditional(self, draft_text: str) -> str: ...


@runtime_checkable
class Embedder(Protocol):
    """Typed text-embedding interface shared across plugins and canonarc."""

    def embed_batch(self, texts: Sequence[str]) -> Sequence[Any]: ...

    def embed_text(self, text: str) -> Any: ...


class TurnContext(BaseModel):
    """Per-turn facts supplied to a participant alongside the legal actions."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    step: int
    participants: tuple[SeatId, ...]
    sanitizer: DraftSanitizer | None = None
    preferred_action_id: str | None = None
    speech_draft_override: str | None = None
    communication_goals: tuple[GoalOption, ...] = ()
    speech_preview_fn: Callable[[str], tuple[BeliefUpdateOp, ...]] | None = None
    actor_stimulus: str = ""


class ProposalBatch(BaseModel):
    """Structured output of one proposer call (slot updates plus validation errors)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    updates: dict[str, str] = Field(default_factory=dict)
    validation_errors: dict[str, tuple[str, ...]] = Field(default_factory=dict)


@runtime_checkable
class GenomeProposer(Protocol):
    """Unified stateless proposer protocol shared by evolution and regret evaluation."""

    def propose(
        self,
        genome: HarnessGenome,
        cases: Sequence[ReflectiveCase] = (),
        target_slots: Sequence[str] | None = None,
        generation: int = 0,
        *,
        metadata: Mapping[str, Any] | None = None,
        archive: Any | None = None,
    ) -> ProposalBatch: ...

    def mark_rejected(
        self,
        genome: HarnessGenome,
        updates: Mapping[str, str],
        target_slots: Sequence[str] = (),
        *,
        reason: str = "",
        metadata: Mapping[str, Any] | None = None,
        archive: Any | None = None,
    ) -> str: ...


@runtime_checkable
class EpisodeEnv(Protocol):
    """A complete, self-describing multi-seat episode."""

    name: str

    def reset(self, *, seed: int | None = None) -> None: ...

    def topology(self) -> GameTopology: ...

    def participants(self) -> tuple[SeatId, ...]: ...

    def epistemic_seed(self, seat_id: SeatId) -> EpistemicSeed: ...

    def initial_observations(self) -> tuple[ObservationEvent, ...]: ...

    def current_stage(self) -> StageSpec | None: ...

    def legal_actions(
        self,
        actor_id: SeatId,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[ActionCandidate, ...]: ...

    def sanitizer_for(self, actor_id: SeatId, stage: StageSpec) -> DraftSanitizer | None: ...

    def communication_goals(
        self,
        actor_id: SeatId,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> tuple[GoalOption, ...]: ...

    def advance_chance(self, stage: StageSpec) -> tuple[ObservationEvent, ...]: ...

    def apply(self, decisions: Sequence[TurnDecision]) -> tuple[ObservationEvent, ...]: ...

    def is_terminal(self) -> bool: ...

    def ground_truth_labels(self) -> Mapping[str, str | Collection[str]]: ...

    def seat_outcomes(self) -> Mapping[SeatId, SeatOutcome]: ...


@runtime_checkable
class EpistemicParticipant(Protocol):
    """A seat agent consuming typed observations and producing typed decisions."""

    participant_id: SeatId

    def initialize_epistemics(self, seed: EpistemicSeed) -> None: ...

    def observe(self, events: Sequence[ObservationEvent]) -> None: ...

    def belief_view(self) -> BeliefView | None: ...

    def decide(
        self,
        stage: StageSpec,
        legal_actions: Sequence[ActionCandidate],
        *,
        context: TurnContext,
    ) -> TurnDecision: ...

    def finish_match(self, outcome: SeatOutcome) -> None: ...

    def exported_world(self) -> Any | None: ...

    def cognitive_trace(self) -> EpisodeCognitiveTrace | None: ...

    def telemetry(self) -> AgentTelemetry | None: ...


class BaseParticipantMixin:
    """No-op defaults so simple rule/anchor opponents implement only observe/decide."""

    participant_id: SeatId

    def initialize_epistemics(self, seed: EpistemicSeed) -> None:  # noqa: ARG002
        return None

    def belief_view(self) -> BeliefView | None:
        return None

    def finish_match(self, outcome: SeatOutcome) -> None:  # noqa: ARG002
        return None

    def exported_world(self) -> Any | None:
        return None

    def cognitive_trace(self) -> EpisodeCognitiveTrace | None:
        return None

    def telemetry(self) -> AgentTelemetry | None:
        return None


@runtime_checkable
class ProjectedFrontierEnv(Protocol):
    """Optional sub-protocol for environments exposing projected action frontiers."""

    def projected_frontier(
        self,
        actor_id: SeatId,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
        max_candidates: int | None = None,
    ) -> tuple[ActionCandidate, ...]: ...


@runtime_checkable
class CheckpointableEnv(Protocol):
    """Optional sub-protocol for omniscient harness checkpoints and replay."""

    def clone_state(self) -> Any: ...

    def restore_state(self, snapshot: Any) -> None: ...


@runtime_checkable
class InfoSetSimulatorEnv(Protocol):
    """Optional sub-protocol for zero-leak determinized info-set lookahead."""

    def determinize(
        self,
        actor_id: SeatId,
        world_assignment: Mapping[str, str],
        *,
        seed: int | None = None,
    ) -> EpisodeEnv: ...


@runtime_checkable
class CoarseLabelEnv(Protocol):
    """Optional sub-protocol for environments with coarse faction/side truth labels."""

    def coarse_ground_truth_labels(self) -> Mapping[str, Collection[str]]: ...


@runtime_checkable
class HindsightEvaluatorEnv(Protocol):
    """Optional sub-protocol supplying omniscient hindsight targets post-episode."""

    def hindsight_targets(self) -> HindsightTarget: ...


@runtime_checkable
class CompositionalActionEnv(Protocol):
    """Optional sub-protocol for environments with multi-part action synthesis."""

    def action_components(
        self,
        actor_id: SeatId,
        stage: StageSpec,
        *,
        belief_view: BeliefView | None = None,
    ) -> Mapping[str, tuple[str, ...]]: ...


@runtime_checkable
class EmbedderAwareEnv(Protocol):
    """Optional sub-protocol for environments that accept an embedding model."""

    def bind_embedder(self, embedder: Embedder | None) -> None: ...


@runtime_checkable
class SpeechPreviewEnv(Protocol):
    """Optional sub-protocol translating candidate speech into standard belief ops."""

    def preview_speech_ops(
        self,
        actor_id: SeatId,
        stage: StageSpec,
        draft_text: str,
    ) -> tuple[BeliefUpdateOp, ...]: ...


@runtime_checkable
class ActorStimulusEnv(Protocol):
    """Optional sub-protocol supplying actor-entitled per-turn prompt stimulus."""

    def actor_stimulus(self, actor_id: SeatId, stage: StageSpec) -> str: ...


__all__ = [
    "ActorStimulusEnv",
    "BaseParticipantMixin",
    "CheckpointableEnv",
    "CoarseLabelEnv",
    "CompositionalActionEnv",
    "DraftSanitizer",
    "Embedder",
    "EmbedderAwareEnv",
    "EpisodeEnv",
    "EpistemicParticipant",
    "GenomeProposer",
    "HindsightEvaluatorEnv",
    "InfoSetSimulatorEnv",
    "ProjectedFrontierEnv",
    "ProposalBatch",
    "SpeechPreviewEnv",
    "TurnContext",
]
