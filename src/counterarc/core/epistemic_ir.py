"""Typed epistemic intermediate representation.

Plugins express observations and action lookahead exclusively through the
discriminated unions defined here.  The runtime never scrapes untyped metadata
dictionaries: every belief update, subset guard, outcome leaf, and coordination
directive has a typed schema.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from canonarc.tom import BeliefSpace
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .channels import ObservationScope, SpeechActSpec
from .discourse import extract_relational_stances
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


class GroupSpaceSpec(BaseModel):
    """Domain-agnostic specification for one auxiliary subgroup belief space."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    space_id: str
    space: BeliefSpace
    members: frozenset[str] = Field(default_factory=frozenset)
    kind: GroupSpaceKind = "own"
    role: GroupSpaceRole = "ally_audience"
    blend_weight: float = 0.5
    keep_when_equal: bool = False

    @field_validator("space_id")
    @classmethod
    def _clean_space_id(cls, value: str) -> str:
        clean = str(value).strip()
        if not clean or clean in {"public", "focal"}:
            raise ValueError(f"invalid group space_id {value!r}")
        return clean

    @field_validator("space")
    @classmethod
    def _copy_space(cls, value: BeliefSpace) -> BeliefSpace:
        if not isinstance(value, BeliefSpace):
            raise TypeError(f"expected BeliefSpace, got {type(value).__name__}")
        return value.copy()

    @field_validator("members", mode="before")
    @classmethod
    def _clean_members(cls, value: Any) -> frozenset[str]:
        if isinstance(value, str):
            return frozenset({value}) if value else frozenset()
        return frozenset(str(member) for member in (value or ()) if str(member))

    @field_validator("blend_weight")
    @classmethod
    def _check_weight(cls, value: float) -> float:
        weight = float(value)
        if weight < 0.0 or weight > 1.0:
            raise ValueError("blend_weight must be in [0, 1]")
        return weight

    @classmethod
    def coerce(cls, raw: GroupSpaceSpec | Mapping[str, Any]) -> GroupSpaceSpec:
        if isinstance(raw, GroupSpaceSpec):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"expected GroupSpaceSpec or Mapping, got {type(raw).__name__}")
        space = raw.get("space")
        if not isinstance(space, BeliefSpace):
            raise TypeError("group space mapping requires a BeliefSpace under 'space'")
        return cls.model_validate(dict(raw))

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> GroupSpaceSpec:
        updates = dict(update) if update else {}
        if "space" in updates:
            space_val = updates["space"]
            if not isinstance(space_val, BeliefSpace):
                raise TypeError(
                    f"expected BeliefSpace, got {type(space_val).__name__}"
                )
            updates["space"] = space_val.copy()
        else:
            updates["space"] = self.space.copy()
        # BeliefSpace internally wraps MappingProxyType (not deep-copyable);
        # all other GroupSpaceSpec fields are immutable scalars/frozenset[str].
        return super().model_copy(update=updates, deep=False)


class EpistemicSeed(BaseModel):
    """Initial belief spaces and fact vocabulary supplied by an environment."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    public_space: BeliefSpace | None = None
    focal_space: BeliefSpace | None = None
    group_spaces: tuple[GroupSpaceSpec, ...] = ()
    fact_predicates: tuple[str, ...] = ()

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> EpistemicSeed:
        updates = dict(update) if update else {}
        raw_public = (
            updates["public_space"] if "public_space" in updates else self.public_space
        )
        if raw_public is not None:
            if not isinstance(raw_public, BeliefSpace):
                raise TypeError(
                    f"expected BeliefSpace, got {type(raw_public).__name__}"
                )
            updates["public_space"] = raw_public.copy()
        raw_focal = (
            updates["focal_space"] if "focal_space" in updates else self.focal_space
        )
        if raw_focal is not None:
            if not isinstance(raw_focal, BeliefSpace):
                raise TypeError(
                    f"expected BeliefSpace, got {type(raw_focal).__name__}"
                )
            updates["focal_space"] = raw_focal.copy()
        raw_groups = (
            updates["group_spaces"] if "group_spaces" in updates else self.group_spaces
        )
        if raw_groups is not None:
            updates["group_spaces"] = tuple(
                spec.model_copy(deep=deep)
                if isinstance(spec, GroupSpaceSpec)
                else GroupSpaceSpec.coerce(spec)
                for spec in raw_groups
            )
        return super().model_copy(update=updates, deep=False)


class CommitmentEffectSpec(BaseModel):
    """A commitment this action would issue if taken."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    predicate: str
    polarity: Literal["affirm", "deny", "include", "exclude"]
    target_ids: tuple[str, ...] = ()


class ActionLikelihoodOp(BaseModel):
    """An observed action with optional per-label behavioral likelihoods."""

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
    scope: ObservationScope = "public"
    group_members: tuple[str, ...] = ()
    force_likelihood_update: bool = False
    commitment_effects: tuple[CommitmentEffectSpec, ...] = ()

    @field_validator("group_members", "condition_entities", "condition_labels", mode="before")
    @classmethod
    def _strip_empty_strings(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            return (value,) if value else ()
        return tuple(str(item) for item in value if str(item))

    @model_validator(mode="after")
    def _normalize_empty_group_scope(self) -> ActionLikelihoodOp:
        if self.scope == "group" and not self.group_members:
            object.__setattr__(self, "scope", "chain")
        return self

    def clamped_to_envelope(
        self,
        event_scope: ObservationScope,
        event_group: Sequence[str] = (),
    ) -> ActionLikelihoodOp:
        """Clamps ``self.scope`` to never exceed the enclosing event's visibility.

        Scope ordering: ``"chain"`` (strictest) < ``"group"`` < ``"public"``.
        """
        if event_scope == "chain":
            if self.scope == "chain" and not self.group_members:
                return self
            return self.model_copy(update={"scope": "chain", "group_members": ()})
        if event_scope == "group":
            clean_group = tuple(dict.fromkeys(str(m) for m in event_group if str(m)))
            if self.scope == "chain" or not clean_group:
                if self.scope == "chain" and not self.group_members:
                    return self
                return self.model_copy(update={"scope": "chain", "group_members": ()})
            if self.scope == "public":
                return self.model_copy(
                    update={"scope": "group", "group_members": clean_group}
                )
            if self.group_members:
                allowed = set(clean_group)
                intersected = tuple(
                    dict.fromkeys(m for m in self.group_members if m in allowed)
                )
                if not intersected:
                    return self.model_copy(
                        update={"scope": "chain", "group_members": ()}
                    )
                if intersected == self.group_members:
                    return self
                return self.model_copy(
                    update={"scope": "group", "group_members": intersected}
                )
            return self.model_copy(
                update={"scope": "group", "group_members": clean_group}
            )
        return self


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
    scope: ObservationScope = "public"
    group_members: tuple[str, ...] = ()

    @field_validator("group_members", mode="before")
    @classmethod
    def _strip_empty_group_members(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            return (value,) if value else ()
        return tuple(str(item) for item in value if str(item))

    def clamped_to_envelope(
        self,
        event_scope: ObservationScope,
        event_group: Sequence[str] = (),
    ) -> RelationalClaimOp:
        """Clamps ``self.scope`` to never exceed the enclosing event's visibility."""
        if event_scope == "chain" or self.scope == "chain":
            if self.scope == "chain" and not self.group_members:
                return self
            return self.model_copy(update={"scope": "chain", "group_members": ()})
        if event_scope == "group":
            clean_group = tuple(dict.fromkeys(str(m) for m in event_group if str(m)))
            if not clean_group:
                return self.model_copy(update={"scope": "chain", "group_members": ()})
            if self.scope == "public":
                return self.model_copy(
                    update={"scope": "group", "group_members": clean_group}
                )
            if self.group_members:
                allowed = set(clean_group)
                intersected = tuple(
                    dict.fromkeys(m for m in self.group_members if m in allowed)
                )
                if not intersected:
                    return self.model_copy(
                        update={"scope": "chain", "group_members": ()}
                    )
                if intersected == self.group_members:
                    return self
                return self.model_copy(
                    update={"scope": "group", "group_members": intersected}
                )
            return self.model_copy(
                update={"scope": "group", "group_members": clean_group}
            )
        if self.scope == "group" and not self.group_members:
            return self.model_copy(update={"scope": "chain", "group_members": ()})
        return self


BeliefUpdateOp = Annotated[
    ActionLikelihoodOp
    | SubsetConstraintOp
    | SubsetCountLikelihoodOp
    | MarkovTransitionOp
    | CommitmentObservedOp
    | RelationalClaimOp,
    Field(discriminator="op_kind"),
]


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
    leaf: LeafSpec = Field(default_factory=lambda: PointLeafSpec())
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


class GoalOption(BaseModel):
    """One candidate focal communication goal with utility and plausibility."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    goal_id: str
    description: str
    public_plausibility: float
    focal_utility: float = 0.0
    undominated: bool = True
    evidence_entities: tuple[str, ...] = ()
    target_labels: tuple[str, ...] = ()
    implied_claims: tuple[RelationalClaimOp, ...] = ()
    fragile_labels: tuple[str, ...] = ()


class HindsightTarget(BaseModel):
    """Omniscient hindsight ground-truth payload for zero-rollout counterfactual critique."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    optimal_action_ids_by_step: dict[int, str] = Field(default_factory=dict)
    true_action_utilities_by_step: dict[int, dict[str, float]] = Field(default_factory=dict)
    optimal_action_ids_by_actor_step: dict[str, dict[int, str]] = Field(default_factory=dict)
    true_action_utilities_by_actor_step: dict[str, dict[int, dict[str, float]]] = Field(
        default_factory=dict
    )
    entity_labels: dict[str, str] = Field(default_factory=dict)

    def optimal_action_id(
        self,
        step: int,
        *,
        actor_id: str | None = None,
    ) -> str | None:
        if actor_id is not None:
            per_actor = self.optimal_action_ids_by_actor_step.get(str(actor_id))
            if per_actor is not None and int(step) in per_actor:
                return per_actor[int(step)]
        return self.optimal_action_ids_by_step.get(int(step))

    def true_action_utilities(
        self,
        step: int,
        *,
        actor_id: str | None = None,
    ) -> Mapping[str, float] | None:
        if actor_id is not None:
            per_actor = self.true_action_utilities_by_actor_step.get(str(actor_id))
            if per_actor is not None and int(step) in per_actor:
                return per_actor[int(step)]
        return self.true_action_utilities_by_step.get(int(step))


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
    "HindsightTarget",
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
