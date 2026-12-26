"""Typed epistemic intermediate representation.

Plugins express observations and action lookahead exclusively through the
discriminated unions defined here.  The runtime never scrapes untyped metadata
dictionaries: every belief update, subset guard, outcome leaf, and coordination
directive has a typed schema.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
import re
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from canonarc.tom import BeliefSpace
from pydantic import BaseModel, ConfigDict, Field

from .channels import ObservationScope, SpeechActSpec
from .topology import SeatId

GroupSpaceMode = Literal["off", "own", "all"]
GroupSpaceKind = Literal["own", "projected"]
GroupSpaceRole = Literal["ally_audience", "adversary_observer", "channel"]
FrontierEnforcement = Literal["hard", "advisory"]
VALID_GROUP_SPACE_MODES: tuple[GroupSpaceMode, ...] = ("off", "own", "all")


@runtime_checkable
class BeliefView(Protocol):
    """Read-only seat-scoped projection of an agent's live belief tracker."""

    focal_id: str

    def marginals(self, space: str = "focal") -> dict[str, dict[str, float]]: ...

    def group_marginals(
        self, target_labels: Collection[str], *, space: str = "focal"
    ) -> dict[str, float]: ...

    def prob_subset_count(
        self,
        entities: Sequence[str],
        target_labels: Collection[str],
        *,
        min_count: int = 0,
        max_count: int | None = None,
        space: str = "focal",
    ) -> float: ...

    def entropies(self) -> dict[str, float]: ...


def normalize_group_space_mode(raw: str | bool | None) -> GroupSpaceMode:
    """Normalizes a CLI/config group-space flag into ``'off' | 'own' | 'all'``."""
    if raw is None or raw is False:
        return "off"
    if raw is True:
        return "all"
    clean = str(raw).strip().lower()
    if not clean or clean == "off":
        return "off"
    if clean in {"own", "all"}:
        return clean  # type: ignore[return-value]
    raise ValueError(
        f"group_space_mode must be one of {list(VALID_GROUP_SPACE_MODES)}, got {raw!r}"
    )


@dataclass(frozen=True)
class GroupSpaceSpec:
    """Domain-agnostic specification for one auxiliary subgroup belief space."""

    space_id: str
    space: BeliefSpace
    members: frozenset[str] = field(default_factory=frozenset)
    kind: GroupSpaceKind = "own"
    role: GroupSpaceRole = "ally_audience"
    blend_weight: float = 0.5
    keep_when_equal: bool = False

    def __post_init__(self) -> None:
        clean_id = str(self.space_id).strip()
        if not clean_id or clean_id in {"public", "focal"}:
            raise ValueError(f"invalid group space_id {self.space_id!r}")
        if self.kind not in {"own", "projected"}:
            raise ValueError(f"invalid group space kind {self.kind!r}")
        if self.role not in {"ally_audience", "adversary_observer", "channel"}:
            raise ValueError(f"invalid group space role {self.role!r}")
        weight = float(self.blend_weight)
        if weight < 0.0 or weight > 1.0:
            raise ValueError("blend_weight must be in [0, 1]")
        object.__setattr__(self, "space_id", clean_id)
        object.__setattr__(self, "space", self.space.copy())
        object.__setattr__(
            self,
            "members",
            frozenset(str(member) for member in self.members if str(member)),
        )
        object.__setattr__(self, "blend_weight", weight)
        object.__setattr__(self, "keep_when_equal", bool(self.keep_when_equal))

    @classmethod
    def coerce(cls, raw: GroupSpaceSpec | Mapping[str, Any]) -> GroupSpaceSpec:
        if isinstance(raw, GroupSpaceSpec):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"expected GroupSpaceSpec or Mapping, got {type(raw).__name__}")
        space = raw.get("space")
        if not isinstance(space, BeliefSpace):
            raise TypeError("group space mapping requires a BeliefSpace under 'space'")
        raw_members = raw.get("members") or ()
        if isinstance(raw_members, str):
            raw_members = (raw_members,)
        return cls(
            space_id=str(raw["space_id"]),
            space=space,
            members=frozenset(str(item) for item in raw_members if str(item)),
            kind=str(raw.get("kind", "own")),  # type: ignore[arg-type]
            role=str(raw.get("role", "ally_audience")),  # type: ignore[arg-type]
            blend_weight=float(raw.get("blend_weight", 0.5)),
            keep_when_equal=bool(raw.get("keep_when_equal", False)),
        )


@dataclass(frozen=True)
class EpistemicSeed:
    """Initial belief spaces and fact vocabulary supplied by an environment."""

    public_space: BeliefSpace | None = None
    focal_space: BeliefSpace | None = None
    group_spaces: tuple[GroupSpaceSpec, ...] = ()
    fact_predicates: tuple[str, ...] = ()


class ActionLikelihoodOp(BaseModel):
    """A observed action with optional per-label behavioral likelihoods."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op_kind: Literal["action_likelihood"] = "action_likelihood"
    actor_id: str
    action: str
    legal_actions: tuple[str, ...] = ()
    public_label_likelihoods: dict[str, float] | None = None
    strategic_label_likelihoods: dict[str, float] | None = None
    condition_entities: tuple[str, ...] = ()
    condition_labels: tuple[str, ...] = ()
    conditioned_label_likelihoods: dict[int, dict[str, float]] | None = None
    approval: bool | None = None
    exposure_labels: tuple[str, ...] | None = None
    domain_context: dict[str, Any] = Field(default_factory=dict)
    scope: Literal["public", "group"] = "public"
    group_members: tuple[str, ...] = ()
    force_likelihood_update: bool = False
    commitment_effects: tuple[CommitmentEffectSpec, ...] = ()


class SubsetConstraintOp(BaseModel):
    """A hard cardinality constraint over a subset of entities."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op_kind: Literal["subset_constraint"] = "subset_constraint"
    entities: tuple[str, ...]
    target_labels: tuple[str, ...]
    min_count: int = 0
    max_count: int | None = None
    reason: str = "observed constraint"


class SubsetCountLikelihoodOp(BaseModel):
    """A binomial subset-count likelihood observation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op_kind: Literal["subset_count_likelihood"] = "subset_count_likelihood"
    entities: tuple[str, ...]
    target_labels: tuple[str, ...]
    observed_count: int
    event_rate: float = 0.75


class MarkovTransitionOp(BaseModel):
    """A latent-state drift transition over the belief space."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op_kind: Literal["markov_transition"] = "markov_transition"
    drift_rate: float = 0.0
    transition_matrix: dict[str, dict[str, float]] | None = None
    entity_transitions: dict[str, dict[str, dict[str, float]]] | None = None
    stationary_entities: tuple[str, ...] = ()
    focal_stationary_entities: tuple[str, ...] = ()
    preserve_eliminated: bool = True


class CommitmentObservedOp(BaseModel):
    """Commitments an actor publicly made in an observed utterance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op_kind: Literal["commitment_observed"] = "commitment_observed"
    actor_id: str
    commitments: tuple[SpeechActSpec, ...] = ()
    summary: str = ""


class RelationalClaimOp(BaseModel):
    """A text-grounded speaker-to-target claim over joint speaker x target beliefs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    op_kind: Literal["relational_claim"] = "relational_claim"
    speaker_id: str
    target_id: str
    claim_kind: Literal["accuse", "vouch", "include", "exclude"]
    polarity: Literal["affirm", "deny", "include", "exclude"]
    target_labels: tuple[str, ...]
    informed_likelihoods: dict[str, tuple[float, float]] = Field(default_factory=dict)
    online_informed_likelihoods: dict[str, tuple[float, float]] | None = None
    uninformed_speaker_labels: tuple[str, ...] = ()
    scope: Literal["public", "group"] = "public"
    group_members: tuple[str, ...] = ()


BeliefUpdateOp = Annotated[
    ActionLikelihoodOp
    | SubsetConstraintOp
    | SubsetCountLikelihoodOp
    | MarkovTransitionOp
    | CommitmentObservedOp
    | RelationalClaimOp,
    Field(discriminator="op_kind"),
]


class CommitmentEffectSpec(BaseModel):
    """A commitment this action would issue if taken."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    predicate: str
    polarity: Literal["affirm", "deny", "include", "exclude"]
    target_ids: tuple[str, ...] = ()


class PointLeafSpec(BaseModel):
    """A point-valued continuation leaf."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    leaf_kind: Literal["point"] = "point"
    value: float = 0.0
    confidence: float = 1.0
    support: float = 1.0
    risk: float = 0.0
    terminal: bool = False
    terminal_utility: float | None = None
    domain_features: dict[str, float] = Field(default_factory=dict)


class CredalLeafSpec(BaseModel):
    """A continuation leaf carrying explicit credal bounds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    leaf_kind: Literal["credal"] = "credal"
    expected: PointLeafSpec = Field(default_factory=PointLeafSpec)
    lower: PointLeafSpec = Field(default_factory=PointLeafSpec)
    upper: PointLeafSpec = Field(default_factory=PointLeafSpec)


class SubsetThresholdLeafSpec(BaseModel):
    """A domain-neutral binomial threshold expectation over a subset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    leaf_kind: Literal["subset_threshold"] = "subset_threshold"
    entities: tuple[str, ...]
    target_labels: tuple[str, ...]
    threshold_count: int = 1
    activation_rate: float = 0.75
    below_threshold_value: float = 1.0
    above_threshold_value: float = 0.0
    risk_scale: float = 0.15
    support: float = 1.0
    domain_features: dict[str, float] = Field(default_factory=dict)


LeafSpec = Annotated[
    PointLeafSpec | CredalLeafSpec | SubsetThresholdLeafSpec,
    Field(discriminator="leaf_kind"),
]


class FragileRoleSurvivalSpec(BaseModel):
    """Discounts positive branch continuation utility by expected adversary identification risk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_labels: tuple[str, ...]
    weight: float = 1.0
    baseline_utility: float = 0.0


class OutcomeBranchSpec(BaseModel):
    """One probabilistic continuation branch of an action."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: str = ""
    probability: float = 1.0
    approvals: dict[SeatId, bool] = Field(default_factory=dict)
    terminal: bool = False
    terminal_utility: float | None = None
    leaf: LeafSpec = Field(
        default_factory=lambda: PointLeafSpec(),
    )
    fragile_survival: FragileRoleSurvivalSpec | None = None
    observation_op: ActionLikelihoodOp | None = None


class SubsetZeroGuard(BaseModel):
    """Marks an action catastrophic if a subset is provably empty of targets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entities: tuple[str, ...]
    target_labels: tuple[str, ...]


class SubsetProbabilityTarget(BaseModel):
    """A belief-shift target expressing a subset-count event probability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entities: tuple[str, ...]
    target_labels: tuple[str, ...]
    min_count: int = 1
    max_count: int | None = None
    scale: float = 1.0


class QuotaCoordinationSpec(BaseModel):
    """Common-knowledge quota: some eligible actors take a passive action."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    coord_kind: Literal["quota"] = "quota"
    active_count: int
    eligible_actors: tuple[SeatId, ...] | None = None
    active_action: str = ""
    passive_action: str = ""


class PartitionCoordinationSpec(BaseModel):
    """Common-knowledge partition: eligible actors take distinct actions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    coord_kind: Literal["partition"] = "partition"
    eligible_actors: tuple[SeatId, ...] | None = None
    ordered_actions: tuple[str, ...] = ()


CoordinationSpec = Annotated[
    QuotaCoordinationSpec | PartitionCoordinationSpec,
    Field(discriminator="coord_kind"),
]


class ActionCandidate(BaseModel):
    """One legal action supplied to an agent for appraisal."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_id: str
    actor_id: SeatId | None = None
    label: str = ""
    terminal: bool = False
    catastrophic: bool = False
    catastrophic_guard: SubsetZeroGuard | None = None
    signaling_preview: ActionLikelihoodOp | None = None
    signaling_target: SubsetProbabilityTarget | None = None
    outcome_branches: tuple[OutcomeBranchSpec, ...] = ()
    coordination: CoordinationSpec | None = None
    commitment_effects: tuple[CommitmentEffectSpec, ...] = ()
    frontier_enforcement: FrontierEnforcement = "hard"
    domain_features: dict[str, Any] = Field(default_factory=dict)


class ObservationEvent(BaseModel):
    """A private, group, chain, or public observation emitted by an environment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    step: int = 0
    kind: str = "observation"
    actor_id: SeatId | None = None
    summary: str = ""
    scope: ObservationScope = "public"
    group_members: tuple[SeatId, ...] = ()
    chain: tuple[SeatId, ...] = ()
    channel_id: str | None = None
    utterance_text: str | None = None
    epistemic_ops: tuple[BeliefUpdateOp, ...] = ()
    supersedes_kind: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class GoalOption:
    """One candidate focal communication goal with utility and plausibility."""

    goal_id: str
    description: str
    public_plausibility: float
    focal_utility: float = 0.0
    undominated: bool = True
    evidence_entities: tuple[str, ...] = ()
    target_labels: tuple[str, ...] = ()
    implied_claims: tuple[RelationalClaimOp, ...] = ()
    fragile_labels: tuple[str, ...] = ()


def extract_relational_stances(
    text: str,
    *,
    actor_id: str,
    entities: Collection[str],
) -> tuple[tuple[str, str, str], ...]:
    """Extracts ``(claim_kind, polarity, target_id)`` stances from verified text.

    Reused by both ``CommitmentParser`` and plugins so claim extraction stays
    domain-agnostic and strictly grounded in the sanitized utterance text.
    """
    clean = str(text).strip()
    if not clean:
        return ()
    clauses = [
        part.strip()
        for part in re.split(
            r"[.!?;]+|\b(?:but|however|while|whereas)\b"
            r"|\band\b(?=\s+(?:i|we|you|they|also|definitely|strongly|now|still|"
            r"do|don't|won't|will|would|wouldn't|can't|cannot|not|never|"
            r"support|approve|endorse|trust|vouch|protect|include|put|add|"
            r"oppose|reject|distrust|accuse|suspect|exclude|leave|keep|remove)\b)",
            clean,
            flags=re.I,
        )
        if part.strip()
    ]
    entity_list = sorted(
        (str(entity) for entity in entities if str(entity)),
        key=lambda item: (-len(item), item),
    )
    speaker = str(actor_id)
    results: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for clause in clauses:
        targets = [
            entity
            for entity in entity_list
            if entity != speaker
            and re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(entity)}(?![A-Za-z0-9_])",
                clause,
                flags=re.I,
            )
        ]
        if not targets:
            continue
        lowered = clause.casefold()
        matches: list[tuple[str, str]] = []
        negated_positive = re.search(
            r"\b(?:won't|will not|wouldn't|would not|do not|don't|cannot|can't|never|not|no longer)\b"
            r"[\w\s-]{0,24}"
            r"\b(?:support|approve|trust|vouch|protect|include|put|add|endorse)\b",
            lowered,
        )
        negated_hostile = re.search(
            r"\b(?:won't|will not|wouldn't|would not|do not|don't|cannot|can't|never|not|no longer)\b"
            r"[\w\s-]{0,24}"
            r"\b(?:oppose|reject|distrust|accuse|suspect|exclude|leave out|keep out|remove)\b",
            lowered,
        )
        if negated_positive is not None:
            if re.search(r"\b(?:include|put|add)\b", lowered):
                matches.append(("exclude", "exclude"))
            else:
                matches.append(("accuse", "deny"))
        elif negated_hostile is not None:
            if re.search(r"\b(?:exclude|leave out|keep out|remove)\b", lowered):
                matches.append(("include", "include"))
            else:
                matches.append(("vouch", "affirm"))
        elif re.search(r"\b(?:oppose|reject|distrust|accuse|suspect)\b", lowered):
            matches.append(("accuse", "deny"))
        elif re.search(r"\b(?:exclude|leave out|keep out|remove)\b", lowered):
            matches.append(("exclude", "exclude"))
        elif re.search(r"\b(?:include|put|add)\b", lowered):
            matches.append(("include", "include"))
        elif re.search(r"\b(?:support|approve|endorse|trust|vouch|protect)\b", lowered):
            matches.append(("vouch", "affirm"))
        for target in targets:
            for claim_kind, polarity in matches:
                key = (claim_kind, polarity, target)
                if key in seen:
                    continue
                seen.add(key)
                results.append(key)
    return tuple(results)


# Rebuild so the forward reference from ActionLikelihoodOp resolves.
ActionLikelihoodOp.model_rebuild()

__all__ = [
    "ActionCandidate",
    "ActionLikelihoodOp",
    "BeliefUpdateOp",
    "BeliefView",
    "CommitmentEffectSpec",
    "CommitmentObservedOp",
    "CoordinationSpec",
    "CredalLeafSpec",
    "EpistemicSeed",
    "FragileRoleSurvivalSpec",
    "FrontierEnforcement",
    "GoalOption",
    "GroupSpaceKind",
    "GroupSpaceMode",
    "GroupSpaceRole",
    "GroupSpaceSpec",
    "LeafSpec",
    "MarkovTransitionOp",
    "OutcomeBranchSpec",
    "PartitionCoordinationSpec",
    "PointLeafSpec",
    "QuotaCoordinationSpec",
    "RelationalClaimOp",
    "SpeechActSpec",
    "SubsetConstraintOp",
    "SubsetCountLikelihoodOp",
    "SubsetProbabilityTarget",
    "SubsetThresholdLeafSpec",
    "SubsetZeroGuard",
    "VALID_GROUP_SPACE_MODES",
    "extract_relational_stances",
    "normalize_group_space_mode",
]
