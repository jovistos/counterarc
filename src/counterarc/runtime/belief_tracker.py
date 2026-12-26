"""Dual-space heterogeneous belief tracking.

The tracker keeps two exact finite distributions over hidden assignments:

* ``public_space`` is updated only from public observations.
* ``focal_space`` is updated from public observations plus private focal
  information and hard cardinality constraints.

An observed action is explained by a mixture of three behavioral components:
uniform noise, public-consensus imitation, and a private-information-conditioned
strategic hypothesis. Per-actor mixture weights and approval propensities are
updated online.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from canonarc.keys import edge_subject_key
from canonarc.models import EpistemicUpdate, StepDelta
from canonarc.tom import (
    ConstraintSpace,
    GoalInferenceResult,
    SubsetCountConstraint,
    infer_actor_goals,
    revise_edge_credence,
)

from counterarc.core.epistemic_ir import (
    VALID_GROUP_SPACE_MODES,
    ActionLikelihoodOp,
    BeliefUpdateOp,
    CommitmentObservedOp,
    GroupSpaceKind,
    GroupSpaceMode,
    GroupSpaceRole,
    GroupSpaceSpec,
    MarkovTransitionOp,
    RelationalClaimOp,
    SubsetConstraintOp,
    SubsetCountLikelihoodOp,
    normalize_group_space_mode,
)
from counterarc.core.sandbox import SandboxedSlotRunner, clamp, safe_float, saturate


@dataclass
class _ActionHistoryLedger:
    """Rolling per-space action counts and transition history."""

    actor_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    actor_totals: dict[str, int] = field(default_factory=dict)
    table_counts: dict[str, int] = field(default_factory=dict)
    table_total: int = 0
    last_actor_action: dict[str, str] = field(default_factory=dict)
    last_table_action: str | None = None
    actor_breaches: dict[str, int] = field(default_factory=dict)

    def record_breach(self, actor_id: str) -> None:
        actor = str(actor_id)
        self.actor_breaches[actor] = self.actor_breaches.get(actor, 0) + 1

    def record(self, actor_id: str, action: str) -> None:
        actor = str(actor_id)
        act = str(action)
        counts = self.actor_counts.setdefault(actor, {})
        counts[act] = counts.get(act, 0) + 1
        self.actor_totals[actor] = self.actor_totals.get(actor, 0) + 1
        self.table_counts[act] = self.table_counts.get(act, 0) + 1
        self.table_total += 1
        self.last_actor_action[actor] = act
        self.last_table_action = act

    def copy(self) -> _ActionHistoryLedger:
        return _ActionHistoryLedger(
            actor_counts={
                actor: dict(counts) for actor, counts in self.actor_counts.items()
            },
            actor_totals=dict(self.actor_totals),
            table_counts=dict(self.table_counts),
            table_total=int(self.table_total),
            last_actor_action=dict(self.last_actor_action),
            last_table_action=self.last_table_action,
            actor_breaches=dict(self.actor_breaches),
        )


@dataclass
class _ClaimHistoryLedger:
    """Rolling per-space cheap-talk claim counts for echo-chamber discounting."""

    speaker_target_counts: dict[tuple[str, str, str], int] = field(default_factory=dict)
    table_target_counts: dict[tuple[str, str], int] = field(default_factory=dict)

    def counts(self, speaker_id: str, target_id: str, polarity: str) -> tuple[int, int]:
        spk = str(speaker_id)
        tgt = str(target_id)
        pol = str(polarity)
        return (
            int(self.speaker_target_counts.get((spk, tgt, pol), 0)),
            int(self.table_target_counts.get((tgt, pol), 0)),
        )

    def record(self, speaker_id: str, target_id: str, polarity: str) -> None:
        spk = str(speaker_id)
        tgt = str(target_id)
        pol = str(polarity)
        self.speaker_target_counts[(spk, tgt, pol)] = (
            self.speaker_target_counts.get((spk, tgt, pol), 0) + 1
        )
        self.table_target_counts[(tgt, pol)] = (
            self.table_target_counts.get((tgt, pol), 0) + 1
        )

    def decay_table_counts(self, factor: float = 0.5) -> None:
        """Decays table-wide echo counts after hard evidence while preserving speaker saturation."""
        scale = clamp(float(factor), 0.0, 1.0)
        if scale <= 0.0:
            self.table_target_counts.clear()
            return
        decayed: dict[tuple[str, str], int] = {}
        for key, count in self.table_target_counts.items():
            new_count = int(math.floor(float(count) * scale))
            if new_count > 0:
                decayed[key] = new_count
        self.table_target_counts = decayed

    def reset(self) -> None:
        self.speaker_target_counts.clear()
        self.table_target_counts.clear()

    def copy(self) -> _ClaimHistoryLedger:
        return _ClaimHistoryLedger(
            speaker_target_counts=dict(self.speaker_target_counts),
            table_target_counts=dict(self.table_target_counts),
        )


@dataclass(frozen=True)
class UtterancePreview:
    """Zero-LLM hypothetical belief outcome of emitting RelationalClaimOps."""

    audience_shift: float
    audience_alignment_delta: float
    public_plausibility: float
    identification_before: float
    identification_after: float
    identification_delta: float
    space_id: str = "public"


@dataclass(frozen=True)
class SpeechEpistemicAppraisal:
    """Zero-LLM hypothetical appraisal of candidate speech BeliefUpdateOps."""

    ally_alignment: float = 0.0
    adversary_exposure: float = 0.0
    public_shift: float = 0.0
    identification_delta: float = 0.0


@dataclass
class _ManagedGroupSpace:
    """Mutable runtime container keeping a group space's actor states isolated."""

    spec: GroupSpaceSpec
    space: ConstraintSpace
    states: dict[str, ActorBeliefState]
    ledger: _ActionHistoryLedger = field(default_factory=_ActionHistoryLedger)
    claim_ledger: _ClaimHistoryLedger = field(default_factory=_ClaimHistoryLedger)

    def copy(self) -> _ManagedGroupSpace:
        return _ManagedGroupSpace(
            spec=self.spec,
            space=self.space.copy(),
            states=dict(self.states),
            ledger=self.ledger.copy(),
            claim_ledger=self.claim_ledger.copy(),
        )


@dataclass(frozen=True)
class TrackerSnapshot:
    """Exact copy of a :class:`HeterogeneousBeliefTracker`'s mutable state."""

    public_space: ConstraintSpace
    focal_space: ConstraintSpace
    initial_log_capacity: float
    group_spaces: tuple[tuple[str, _ManagedGroupSpace], ...]
    states: dict[str, ActorBeliefState]
    public_states: dict[str, ActorBeliefState]
    public_ledger: _ActionHistoryLedger
    focal_ledger: _ActionHistoryLedger
    public_claim_ledger: _ClaimHistoryLedger
    focal_claim_ledger: _ClaimHistoryLedger
    recent_breach_actors: frozenset[str]
    features_calls: int
    candidate_actors: tuple[str, ...]
    modulation_records: tuple[dict[str, Any], ...] = ()


class TrackerBeliefView:
    """Read-only seat-scoped projection of a :class:`HeterogeneousBeliefTracker`."""

    def __init__(self, tracker: HeterogeneousBeliefTracker) -> None:
        self._tracker = tracker
        self.focal_id: str = tracker.focal_id

    def marginals(self, space: str = "focal") -> dict[str, dict[str, float]]:
        return self._tracker.get_space(space).marginals()

    def group_marginals(
        self, target_labels: Collection[str], *, space: str = "focal"
    ) -> dict[str, float]:
        return self._tracker.get_space(space).group_marginals(target_labels)

    def prob_subset_count(
        self,
        entities: Sequence[str],
        target_labels: Collection[str],
        *,
        min_count: int = 0,
        max_count: int | None = None,
        space: str = "focal",
    ) -> float:
        return float(
            self._tracker.get_space(space).prob_subset_count(
                entities,
                target_labels,
                min_count=min_count,
                max_count=max_count,
            )
        )

    def entropies(self) -> dict[str, float]:
        return self._tracker.entropies()


@dataclass(frozen=True)
class ActionObservation:
    """A public, group, or private action with optional per-label behavioral models."""

    actor_id: str
    action: str
    legal_actions: tuple[str, ...] = ()
    public_label_likelihoods: Mapping[str, float] | None = None
    strategic_label_likelihoods: Mapping[str, float] | None = None
    condition_entities: tuple[str, ...] = ()
    condition_labels: tuple[str, ...] = ()
    conditioned_label_likelihoods: Mapping[int, Mapping[str, float]] | None = None
    approval: bool | None = None
    exposure_labels: tuple[str, ...] | None = None
    domain_context: Mapping[str, Any] = field(default_factory=dict)
    public: bool = True
    group_members: tuple[str, ...] = ()
    force_likelihood_update: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "legal_actions", tuple(str(a) for a in self.legal_actions))
        object.__setattr__(
            self,
            "group_members",
            tuple(str(member) for member in self.group_members if str(member)),
        )
        if self.exposure_labels is not None:
            object.__setattr__(
                self,
                "exposure_labels",
                tuple(str(lbl) for lbl in self.exposure_labels),
            )
        if self.public_label_likelihoods is not None:
            object.__setattr__(
                self,
                "public_label_likelihoods",
                {str(k): float(v) for k, v in self.public_label_likelihoods.items()},
            )
        if self.strategic_label_likelihoods is not None:
            object.__setattr__(
                self,
                "strategic_label_likelihoods",
                {str(k): float(v) for k, v in self.strategic_label_likelihoods.items()},
            )
        object.__setattr__(
            self,
            "condition_entities",
            tuple(str(entity) for entity in self.condition_entities if str(entity)),
        )
        object.__setattr__(
            self,
            "condition_labels",
            tuple(str(label) for label in self.condition_labels if str(label)),
        )
        if self.conditioned_label_likelihoods is not None:
            object.__setattr__(
                self,
                "conditioned_label_likelihoods",
                {
                    int(k): {str(lbl): float(v) for lbl, v in mapping.items()}
                    for k, mapping in self.conditioned_label_likelihoods.items()
                },
            )
        object.__setattr__(self, "domain_context", dict(self.domain_context))
        object.__setattr__(self, "force_likelihood_update", bool(self.force_likelihood_update))


@dataclass(frozen=True)
class ActorBeliefState:
    """Online per-actor behavioral mixture and approval propensity."""

    mixture_weights: tuple[float, float, float]
    alpha: float
    approval_successes: int = 0
    approval_failures: int = 0


@dataclass(frozen=True)
class _Modulation:
    """Clamped, finite Core modulation parameters returned by the genome slot."""

    evidence_sharpness: float
    strategic_bias: float
    noise_blend: float
    mixture_decay: float = 0.0
    label_multipliers: Mapping[str, float] = field(default_factory=dict)


def _world_probabilities(space: ConstraintSpace) -> np.ndarray:
    finite = np.isfinite(space.log_weights)
    if not bool(finite.any()):
        return np.zeros(space.log_weights.shape, dtype=float)
    max_log = float(np.max(space.log_weights[finite]))
    weights = np.where(finite, np.exp(space.log_weights - max_log), 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return np.zeros(space.log_weights.shape, dtype=float)
    return weights / total


def _entity_tv(
    left: Mapping[str, float], right: Mapping[str, float]
) -> float:
    """Total-variation distance between two label distributions for a single entity."""
    if not left or not right:
        return 0.0
    labels = set(left) | set(right)
    total_variation = 0.5 * sum(
        abs(float(left.get(label, 0.0)) - float(right.get(label, 0.0)))
        for label in labels
    )
    return min(1.0, max(0.0, total_variation))


def belief_shift(before: Mapping[str, Mapping[str, float]], after: Mapping[str, Mapping[str, float]]) -> float:
    """Average total-variation distance between two marginal belief tables."""
    if not before or not after:
        return 0.0
    totals: list[float] = []
    for entity_id, before_labels in before.items():
        after_labels = after.get(entity_id)
        if after_labels is None:
            continue
        totals.append(_entity_tv(before_labels, after_labels))
    return sum(totals) / len(totals) if totals else 0.0


def _distributions_equal(
    left: ConstraintSpace, right: ConstraintSpace, *, tol: float = 1e-9
) -> bool:
    """Checks whether two ConstraintSpaces assign identical world probabilities."""
    if tuple(left.entities) != tuple(right.entities) or tuple(left.labels) != tuple(right.labels):
        return False
    left_probs = _world_probabilities(left)
    right_probs = _world_probabilities(right)
    if (
        left.label_matrix.shape == right.label_matrix.shape
        and np.array_equal(left.label_matrix, right.label_matrix)
    ):
        return bool(np.allclose(left_probs, right_probs, atol=tol, rtol=0.0))
    left_map = {
        tuple(int(v) for v in row): float(prob)
        for row, prob in zip(left.label_matrix, left_probs, strict=False)
        if float(prob) > tol
    }
    right_map = {
        tuple(int(v) for v in row): float(prob)
        for row, prob in zip(right.label_matrix, right_probs, strict=False)
        if float(prob) > tol
    }
    keys = set(left_map) | set(right_map)
    return all(abs(left_map.get(key, 0.0) - right_map.get(key, 0.0)) <= tol for key in keys)


def _space_receives_scope(
    spec: GroupSpaceSpec,
    *,
    scope: str,
    group_members: Collection[str] = (),
) -> bool:
    if scope == "public":
        return True
    if scope == "group":
        clean_group = {str(member) for member in group_members if str(member)}
        return bool(spec.members) and spec.members.issubset(clean_group)
    return False


class HeterogeneousBeliefTracker:
    """Exact dual/multi-space tracker with L0/L1/L2 behavioral marginalization."""

    def __init__(
        self,
        public_space: ConstraintSpace,
        focal_space: ConstraintSpace | None = None,
        *,
        focal_id: str,
        slot_runner: SandboxedSlotRunner,
        actor_ids: Sequence[str] | None = None,
        mixture_prior: tuple[float, float, float] = (1.0, 1.0, 1.0),
        approval_prior: tuple[float, float] = (1.0, 1.0),
        likelihood_floor: float = 1e-3,
        group_spaces: Sequence[GroupSpaceSpec | Mapping[str, Any]] = (),
        group_space_mode: GroupSpaceMode | str | bool = "off",
        enable_claim_updates: bool = True,
    ) -> None:
        if tuple(public_space.entities) != tuple(
            focal_space.entities if focal_space is not None else public_space.entities
        ):
            raise ValueError("public_space and focal_space must share entities")
        if focal_space is not None and tuple(public_space.labels) != tuple(focal_space.labels):
            raise ValueError("public_space and focal_space must share labels")
        if focal_id not in public_space.entities:
            raise ValueError(f"focal_id {focal_id!r} is not in the constraint space")
        if likelihood_floor <= 0.0 or likelihood_floor > 1.0:
            raise ValueError("likelihood_floor must be in (0, 1]")
        if len(mixture_prior) != 3 or any(value < 0.0 for value in mixture_prior):
            raise ValueError("mixture_prior must contain three non-negative weights")
        if sum(mixture_prior) <= 0.0:
            raise ValueError("mixture_prior must have positive total mass")
        self.public_space = public_space.copy()
        self.focal_space = (focal_space or public_space).copy()
        self._initial_log_capacity = math.log(max(2, self.public_space.support_size()))
        self.focal_id = str(focal_id)
        self.slot_runner = slot_runner
        self.likelihood_floor = float(likelihood_floor)
        self._recent_breach_actors: set[str] = set()
        self.approval_prior = (float(approval_prior[0]), float(approval_prior[1]))
        self._mixture_prior = tuple(float(value) for value in mixture_prior)
        normalized_prior = tuple(
            value / sum(self._mixture_prior) for value in self._mixture_prior
        )
        self._normalized_prior = normalized_prior
        self._public_ledger = _ActionHistoryLedger()
        self._focal_ledger = _ActionHistoryLedger()
        self._public_claim_ledger = _ClaimHistoryLedger()
        self._focal_claim_ledger = _ClaimHistoryLedger()
        self.enable_claim_updates: bool = bool(enable_claim_updates)
        candidate_actors = (
            tuple(str(actor) for actor in actor_ids)
            if actor_ids is not None
            else tuple(public_space.entities)
        )
        self._candidate_actors = candidate_actors
        self._states: dict[str, ActorBeliefState] = {
            actor: self._initial_state(normalized_prior) for actor in candidate_actors
        }
        self._public_states: dict[str, ActorBeliefState] = {
            actor: self._initial_state(normalized_prior) for actor in candidate_actors
        }
        self.group_space_mode: GroupSpaceMode = normalize_group_space_mode(group_space_mode)
        self._group_spaces: dict[str, _ManagedGroupSpace] = {}
        self._features_calls = 0
        self._modulation_records: list[dict[str, Any]] = []
        self._max_captured_modulations = 64
        for raw_spec in group_spaces:
            self.register_group_space(raw_spec)

    @property
    def modulation_records(self) -> tuple[dict[str, Any], ...]:
        """Bounded raw focal ``likelihood_modulator.py`` replay records."""
        return tuple(dict(item) for item in self._modulation_records)

    def belief_view(self) -> TrackerBeliefView:
        """Returns a read-only seat-scoped projection of this tracker."""
        return TrackerBeliefView(self)

    def snapshot(self) -> TrackerSnapshot:
        """Captures an exact, isolated snapshot of all tracker spaces and ledgers."""
        return TrackerSnapshot(
            public_space=self.public_space.copy(),
            focal_space=self.focal_space.copy(),
            initial_log_capacity=float(self._initial_log_capacity),
            group_spaces=tuple(
                (space_id, managed.copy())
                for space_id, managed in self._group_spaces.items()
            ),
            states=dict(self._states),
            public_states=dict(self._public_states),
            public_ledger=self._public_ledger.copy(),
            focal_ledger=self._focal_ledger.copy(),
            public_claim_ledger=self._public_claim_ledger.copy(),
            focal_claim_ledger=self._focal_claim_ledger.copy(),
            recent_breach_actors=frozenset(self._recent_breach_actors),
            features_calls=int(self._features_calls),
            candidate_actors=tuple(self._candidate_actors),
            modulation_records=tuple(dict(item) for item in self._modulation_records),
        )

    def restore(self, snap: TrackerSnapshot) -> None:
        """Restores all mutable tracker state from ``snap`` with fresh copies."""
        self.public_space = snap.public_space.copy()
        self.focal_space = snap.focal_space.copy()
        self._initial_log_capacity = float(snap.initial_log_capacity)
        self._group_spaces = {
            space_id: managed.copy() for space_id, managed in snap.group_spaces
        }
        self._states = dict(snap.states)
        self._public_states = dict(snap.public_states)
        self._public_ledger = snap.public_ledger.copy()
        self._focal_ledger = snap.focal_ledger.copy()
        self._public_claim_ledger = snap.public_claim_ledger.copy()
        self._focal_claim_ledger = snap.focal_claim_ledger.copy()
        self._recent_breach_actors = set(snap.recent_breach_actors)
        self._features_calls = int(snap.features_calls)
        self._candidate_actors = tuple(snap.candidate_actors)
        self._modulation_records = [dict(item) for item in snap.modulation_records]

    def fork(self) -> HeterogeneousBeliefTracker:
        """Returns an independent clone sharing no mutable state with ``self``."""
        snap = self.snapshot()
        clone = object.__new__(HeterogeneousBeliefTracker)
        clone.focal_id = self.focal_id
        clone.slot_runner = self.slot_runner
        clone.likelihood_floor = self.likelihood_floor
        clone.approval_prior = self.approval_prior
        clone._mixture_prior = self._mixture_prior
        clone._normalized_prior = self._normalized_prior
        clone.group_space_mode = self.group_space_mode
        clone.enable_claim_updates = self.enable_claim_updates
        clone._max_captured_modulations = self._max_captured_modulations
        clone.restore(snap)
        return clone

    def _initial_state(self, weights: Sequence[float]) -> ActorBeliefState:
        prior_a, prior_b = self.approval_prior
        return ActorBeliefState(
            mixture_weights=(float(weights[0]), float(weights[1]), float(weights[2])),
            alpha=prior_a / (prior_a + prior_b),
        )

    def _ensure_actor_in(
        self, states: dict[str, ActorBeliefState], actor_id: str
    ) -> ActorBeliefState:
        actor = str(actor_id)
        state = states.get(actor)
        if state is None:
            state = self._initial_state(self._normalized_prior)
            states[actor] = state
        return state

    def _ensure_actor(self, actor_id: str) -> ActorBeliefState:
        return self._ensure_actor_in(self._states, actor_id)

    def register_group_space(
        self, raw_spec: GroupSpaceSpec | Mapping[str, Any]
    ) -> bool:
        """Registers an auxiliary group space if permitted by ``group_space_mode``."""
        if self.group_space_mode == "off":
            return False
        spec = GroupSpaceSpec.coerce(raw_spec)
        if not isinstance(spec.space, ConstraintSpace):
            raise TypeError(
                f"HeterogeneousBeliefTracker requires ConstraintSpace for group space "
                f"{spec.space_id!r}, got {type(spec.space).__name__}"
            )
        if self.group_space_mode == "own" and spec.kind != "own":
            return False
        if tuple(spec.space.entities) != tuple(self.public_space.entities):
            raise ValueError("group space must share entities with public_space")
        if tuple(spec.space.labels) != tuple(self.public_space.labels):
            raise ValueError("group space must share labels with public_space")
        if not spec.keep_when_equal:
            if _distributions_equal(spec.space, self.public_space):
                return False
            if spec.kind == "own" and _distributions_equal(spec.space, self.focal_space):
                return False
        self._group_spaces[spec.space_id] = _ManagedGroupSpace(
            spec=spec,
            space=spec.space.copy(),
            states={
                actor: self._initial_state(self._normalized_prior)
                for actor in self._candidate_actors
            },
        )
        return True

    @property
    def group_spaces(self) -> Mapping[str, ConstraintSpace]:
        return {space_id: managed.space for space_id, managed in self._group_spaces.items()}

    @property
    def group_space_specs(self) -> Mapping[str, GroupSpaceSpec]:
        return {space_id: managed.spec for space_id, managed in self._group_spaces.items()}

    def group_space_ids(
        self,
        *,
        kind: GroupSpaceKind | None = None,
        role: GroupSpaceRole | None = None,
    ) -> tuple[str, ...]:
        return tuple(
            space_id
            for space_id, managed in self._group_spaces.items()
            if (kind is None or managed.spec.kind == kind)
            and (role is None or managed.spec.role == role)
        )

    def group_actor_states(self, space_id: str) -> Mapping[str, ActorBeliefState]:
        managed = self._group_spaces.get(str(space_id))
        if managed is None:
            raise KeyError(f"unknown group space {space_id!r}")
        return dict(managed.states)

    def get_space(self, space: str = "focal") -> ConstraintSpace:
        key = str(space)
        if key == "focal":
            return self.focal_space
        if key == "public":
            return self.public_space
        managed = self._group_spaces.get(key)
        if managed is None:
            raise KeyError(f"unknown belief space {space!r}")
        return managed.space

    @property
    def actor_states(self) -> Mapping[str, ActorBeliefState]:
        return dict(self._states)

    def mixture_weights(self, actor_id: str) -> tuple[float, float, float]:
        return self._ensure_actor(actor_id).mixture_weights

    def approval_propensity(self, actor_id: str) -> float:
        return self._ensure_actor(actor_id).alpha

    # -- Core telemetry & Bayesian mixture components -------------------
    @staticmethod
    def _should_skip_update(observation: ActionObservation) -> bool:
        """Forced singleton moves carry zero voluntary choice signal."""
        return len(observation.legal_actions) == 1 and not observation.force_likelihood_update

    def _conditioned_lookup(
        self,
        observation: ActionObservation,
        space: ConstraintSpace,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
        """Builds ``(M, clamped_counts, actor_label_ids, k_max)`` for world-conditioned likelihoods.

        Returns ``None`` when conditioning fields are absent or do not overlap ``space``.
        """
        table = observation.conditioned_label_likelihoods
        if not table or not observation.condition_entities or not observation.condition_labels:
            return None
        actor_id = observation.actor_id
        if actor_id not in space.entities:
            return None
        cond_cols = [
            space.entities.index(entity)
            for entity in observation.condition_entities
            if entity in space.entities
        ]
        cond_label_ids = [
            space.labels.index(label)
            for label in observation.condition_labels
            if label in space.labels
        ]
        if not cond_cols or not cond_label_ids:
            return None
        k_max = max(0, max(int(k) for k in table))
        floor = self.likelihood_floor
        base_map = (
            observation.strategic_label_likelihoods
            or observation.public_label_likelihoods
        )
        n_labels = len(space.labels)
        matrix = np.full((k_max + 1, n_labels), floor, dtype=float)
        last_row: Mapping[str, float] | None = None
        for k in range(k_max + 1):
            row_map = table.get(k)
            if row_map is not None:
                last_row = row_map
            effective = row_map if row_map is not None else last_row
            for l_idx, label in enumerate(space.labels):
                if effective is not None and label in effective:
                    val = float(effective[label])
                elif base_map is not None and label in base_map:
                    val = float(base_map[label])
                else:
                    val = floor
                matrix[k, l_idx] = max(floor, val)
        counts = np.isin(space.label_matrix[:, cond_cols], cond_label_ids).sum(axis=1)
        clamped_counts = np.clip(counts, 0, k_max)
        actor_col = space.entities.index(actor_id)
        actor_label_ids = space.label_matrix[:, actor_col]
        return matrix, clamped_counts, actor_label_ids, k_max

    def _public_conditioned_by_label(
        self,
        observation: ActionObservation,
        matrix: np.ndarray,
        k_max: int,
    ) -> np.ndarray:
        """Marginalizes ``matrix`` strictly over ``self.public_space`` probabilities per actor label."""
        floor = self.likelihood_floor
        n_labels = matrix.shape[1]
        pub_space = self.public_space
        pub_actor_id = observation.actor_id
        pub_cond_cols = [
            pub_space.entities.index(entity)
            for entity in observation.condition_entities
            if entity in pub_space.entities
        ]
        pub_cond_label_ids = [
            pub_space.labels.index(label)
            for label in observation.condition_labels
            if label in pub_space.labels
        ]
        if (
            pub_actor_id not in pub_space.entities
            or not pub_cond_cols
            or not pub_cond_label_ids
        ):
            return np.maximum(floor, matrix.mean(axis=0))
        pub_probs = _world_probabilities(pub_space)
        pub_counts = np.clip(
            np.isin(pub_space.label_matrix[:, pub_cond_cols], pub_cond_label_ids).sum(
                axis=1
            ),
            0,
            k_max,
        )
        pub_actor_ids = pub_space.label_matrix[:, pub_space.entities.index(pub_actor_id)]
        pub_lik = np.maximum(floor, matrix[pub_counts, pub_actor_ids])
        total_mass = float(np.sum(pub_probs))
        fallback_mean = (
            float(np.sum(pub_probs * pub_lik) / total_mass)
            if total_mass > 0.0
            else float(np.mean(matrix))
        )
        pub_by_label = np.full(n_labels, max(floor, fallback_mean), dtype=float)
        for l_idx in range(n_labels):
            mask = pub_actor_ids == l_idx
            mass = float(np.sum(pub_probs[mask]))
            if mass > 0.0:
                pub_by_label[l_idx] = max(
                    floor, float(np.sum(pub_probs[mask] * pub_lik[mask]) / mass)
                )
            else:
                pub_by_label[l_idx] = max(floor, float(np.mean(matrix[:, l_idx])))
        return pub_by_label

    @staticmethod
    def _intrinsic_diagnosticity(
        observation: ActionObservation, space: ConstraintSpace
    ) -> tuple[float, float]:
        """Returns ``(likelihood_spread, tv_from_uniform)`` over active labels."""
        mapping = observation.strategic_label_likelihoods or observation.public_label_likelihoods
        if not mapping:
            return 0.0, 0.0
        vals = [
            max(0.0, float(mapping[label]))
            for label in space.labels
            if label in mapping
        ]
        if len(vals) < 2:
            return 0.0, 0.0
        spread = float(max(vals) - min(vals))
        total = float(sum(vals))
        if total <= 0.0 or not math.isfinite(total):
            return max(0.0, spread), 0.0
        n = len(vals)
        uniform_p = 1.0 / float(n)
        tv = 0.5 * sum(abs((v / total) - uniform_p) for v in vals)
        return max(0.0, spread), min(1.0, max(0.0, float(tv)))

    def _capacity_entropy(self, space: ConstraintSpace) -> float:
        """Prior-capacity-normalized entropy in ``[0.0, 1.0]``."""
        if space.support_size() <= 1:
            return 0.0
        raw = space.entropy(normalized=False) / self._initial_log_capacity
        return clamp(raw, 0.0, 1.0)

    def _modulation_payload(
        self,
        observation: ActionObservation,
        space: ConstraintSpace,
        *,
        space_kind: Literal["public", "focal", "group"],
        observer_id: str,
        ledger: _ActionHistoryLedger,
        include_recent_breaches: bool = True,
    ) -> dict[str, Any]:
        actor = str(observation.actor_id)
        act = str(observation.action)
        actor_count = int(ledger.actor_counts.get(actor, {}).get(act, 0))
        actor_total = int(ledger.actor_totals.get(actor, 0))
        table_count = int(ledger.table_counts.get(act, 0))
        table_total = int(ledger.table_total)
        spread, tv_uniform = self._intrinsic_diagnosticity(observation, space)
        choice_count = len(observation.legal_actions)
        actor_action_share = (
            float(actor_count) / float(actor_total) if actor_total > 0 else 0.0
        )
        table_action_share = (
            float(table_count) / float(table_total) if table_total > 0 else 0.0
        )
        labels = tuple(str(label) for label in space.labels)
        raw_prior = space.marginals().get(actor, {})
        actor_prior = {
            label: safe_float(
                raw_prior.get(label, 0.0) if isinstance(raw_prior, Mapping) else 0.0,
                0.0,
            )
            for label in labels
        }
        source_likelihoods = (
            observation.strategic_label_likelihoods
            or observation.public_label_likelihoods
        )
        cond_lookup = self._conditioned_lookup(observation, space)
        if cond_lookup is not None:
            matrix, clamped_counts, actor_label_ids, _k_max = cond_lookup
            world_lik = np.maximum(
                self.likelihood_floor, matrix[clamped_counts, actor_label_ids]
            )
            probs = _world_probabilities(space)
            label_likelihoods = {}
            for l_idx, label in enumerate(labels):
                mask = actor_label_ids == l_idx
                mass = float(np.sum(probs[mask]))
                if mass > 0.0:
                    label_likelihoods[label] = max(
                        self.likelihood_floor,
                        float(np.sum(probs[mask] * world_lik[mask]) / mass),
                    )
                else:
                    label_likelihoods[label] = max(
                        self.likelihood_floor,
                        float(np.mean(matrix[:, l_idx])),
                    )
            cond_vals = [label_likelihoods[label] for label in labels]
            if len(cond_vals) >= 2:
                spread = float(max(cond_vals) - min(cond_vals))
                total_vals = float(sum(cond_vals))
                if total_vals > 0.0 and math.isfinite(total_vals):
                    uniform_p = 1.0 / float(len(cond_vals))
                    tv_uniform = min(
                        1.0,
                        max(0.0, 0.5 * sum(abs((v / total_vals) - uniform_p) for v in cond_vals)),
                    )
        elif source_likelihoods:
            label_likelihoods = {
                label: max(
                    self.likelihood_floor,
                    safe_float(
                        source_likelihoods.get(label, self.likelihood_floor),
                        self.likelihood_floor,
                    ),
                )
                for label in labels
            }
        else:
            uniform_weight = 1.0 / float(len(labels)) if labels else 0.0
            label_likelihoods = {
                label: max(self.likelihood_floor, uniform_weight) for label in labels
            }
        last_actor_action = ledger.last_actor_action.get(actor)
        last_table_action = ledger.last_table_action
        prior_mass = sum(max(0.0, float(actor_prior.get(label, 0.0))) for label in labels)
        peak_action_likelihood = max(
            (float(label_likelihoods.get(label, self.likelihood_floor)) for label in labels),
            default=0.0,
        )
        if peak_action_likelihood > 0.0 and prior_mass > 0.0:
            expected_action_likelihood = (
                sum(
                    max(0.0, float(actor_prior.get(label, 0.0)))
                    * float(label_likelihoods.get(label, self.likelihood_floor))
                    for label in labels
                )
                / prior_mass
            )
            prior_plausibility = clamp(
                expected_action_likelihood / max(peak_action_likelihood, 1e-12),
                0.0,
                1.0,
            )
        else:
            expected_action_likelihood = 0.0
            prior_plausibility = 1.0
        prior_surprise = clamp(1.0 - prior_plausibility, 0.0, 1.0)
        if choice_count >= 2 and actor_total > 0:
            expected_rate = (
                clamp(expected_action_likelihood, 1e-3, 1.0)
                if peak_action_likelihood <= 1.0
                else (1.0 / float(max(1, choice_count)))
            )
            actor_frequency_excess = actor_action_share - expected_rate
        else:
            actor_frequency_excess = 0.0
        empirical_surprise = (
            (1.0 / max(1, choice_count)) - table_action_share
            if table_total > 0 and choice_count > 1
            else 0.0
        )
        t_rel = saturate(table_total, 6.0)
        blended_surprise = clamp(
            (1.0 - 0.5 * t_rel) * prior_surprise + (0.5 * t_rel) * empirical_surprise,
            -1.0,
            1.0,
        )
        return {
            "action": act,
            "actor_id": actor,
            "observer_id": str(observer_id),
            "space_kind": space_kind,
            "is_self_actor": bool(actor == str(observer_id)),
            "choice_count": choice_count,
            "actor_action_count": actor_count,
            "actor_total_actions": actor_total,
            "actor_action_share": actor_action_share,
            "is_novel_for_actor": actor_count == 0,
            "table_action_count": table_count,
            "table_action_share": table_action_share,
            "last_actor_action": last_actor_action,
            "last_table_action": last_table_action,
            "likelihood_spread": float(spread),
            "likelihood_tv_from_uniform": float(tv_uniform),
            "labels": labels,
            "label_likelihoods": label_likelihoods,
            "actor_prior": actor_prior,
            "actor_reliability": saturate(actor_total, 3.0),
            "table_reliability": t_rel,
            "is_repeat_actor": bool(
                last_actor_action is not None and last_actor_action == act
            ),
            "is_repeat_table": bool(
                last_table_action is not None and last_table_action == act
            ),
            "expected_action_likelihood": float(expected_action_likelihood),
            "prior_plausibility": float(prior_plausibility),
            "prior_surprise": float(prior_surprise),
            "actor_frequency_excess": float(actor_frequency_excess),
            "table_surprise": float(blended_surprise),
            "consensus_excess": (
                actor_action_share - table_action_share
                if actor_total > 0 and table_total > 0
                else 0.0
            ),
            "choice_freedom": saturate(max(0, choice_count - 1), 3.0),
            "space_entropy": float(self._capacity_entropy(space)),
            "is_actor_pinned": bool(
                actor_prior and max(actor_prior.values()) >= 1.0 - 1e-9
            ),
            "actor_breach_count": int(ledger.actor_breaches.get(actor, 0)),
            "actor_breach_rate": float(
                clamp(
                    ledger.actor_breaches.get(actor, 0) / max(1, actor_total),
                    0.0,
                    1.0,
                )
            ),
            "broke_recent_commitment": bool(
                include_recent_breaches and actor in self._recent_breach_actors
            ),
            "domain_context": dict(observation.domain_context),
        }

    def _modulate(
        self,
        observation: ActionObservation,
        space: ConstraintSpace,
        *,
        space_kind: Literal["public", "focal", "group"],
        observer_id: str,
        ledger: _ActionHistoryLedger,
        is_preview: bool = False,
        payload: Mapping[str, Any] | None = None,
    ) -> _Modulation:
        """Calls ``likelihood_modulator.py`` and clamps to Core-safe finite bounds."""
        if not is_preview:
            self._features_calls += 1
        effective_payload = (
            dict(payload)
            if payload is not None
            else self._modulation_payload(
                observation,
                space,
                space_kind=space_kind,
                observer_id=observer_id,
                ledger=ledger,
                include_recent_breaches=not is_preview,
            )
        )
        raw = self.slot_runner.call(
            "likelihood_modulator.py",
            "modulate_observation",
            effective_payload,
        )
        mapping = dict(raw) if isinstance(raw, Mapping) else {}

        def _bounded(raw_value: Any, default: float, lo: float, hi: float) -> float:
            if isinstance(raw_value, bool) or raw_value is None:
                return default
            try:
                f = float(raw_value)
            except (TypeError, ValueError):
                return default
            if not math.isfinite(f):
                return default
            return max(lo, min(hi, f))

        sharpness = _bounded(
            mapping.get("evidence_sharpness", 1.0), 1.0, 0.0, 4.0
        )
        strategic_bias = _bounded(
            mapping.get("strategic_bias", 1.0), 1.0, 0.25, 4.0
        )
        noise_blend = _bounded(mapping.get("noise_blend", 0.0), 0.0, 0.0, 0.95)
        mixture_decay = _bounded(
            mapping.get("mixture_decay", 0.0), 0.0, 0.0, 0.50
        )
        label_multipliers: dict[str, float] = {}
        raw_multipliers = mapping.get("label_multipliers")
        if isinstance(raw_multipliers, Mapping):
            for label, value in raw_multipliers.items():
                if not isinstance(label, str):
                    continue
                label_multipliers[label] = _bounded(value, 1.0, 0.10, 10.0)
        return _Modulation(
            evidence_sharpness=sharpness,
            strategic_bias=strategic_bias,
            noise_blend=noise_blend,
            mixture_decay=mixture_decay,
            label_multipliers=label_multipliers,
        )

    def _raw_components(
        self,
        observation: ActionObservation,
        space: ConstraintSpace,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns proper unscaled ``(L0_uniform, L1_consensus, L2_strategic)`` arrays."""
        actor_id = observation.actor_id
        if actor_id not in space.entities:
            raise ValueError(f"actor {actor_id!r} is not in the constraint space")
        actor_column = space.entities.index(actor_id)
        actor_labels = [
            space.labels[int(label_index)]
            for label_index in space.label_matrix[:, actor_column]
        ]
        legal_count = len(observation.legal_actions)
        uniform_probability = 1.0 / float(legal_count) if legal_count > 0 else 0.5
        uniform = np.full(len(actor_labels), uniform_probability, dtype=float)

        public_mapping = observation.public_label_likelihoods
        strategic_mapping = observation.strategic_label_likelihoods
        floor = self.likelihood_floor

        cond_lookup = self._conditioned_lookup(observation, space)
        if cond_lookup is not None:
            matrix, clamped_counts, actor_label_ids, k_max = cond_lookup
            strategic = np.maximum(floor, matrix[clamped_counts, actor_label_ids])
            pub_by_label = self._public_conditioned_by_label(observation, matrix, k_max)
            public = np.maximum(floor, pub_by_label[actor_label_ids])
            return uniform, public, strategic

        if strategic_mapping is not None:
            strategic = np.asarray(
                [max(floor, float(strategic_mapping.get(label, floor))) for label in actor_labels],
                dtype=float,
            )
        elif public_mapping is not None:
            strategic = np.asarray(
                [max(floor, float(public_mapping.get(label, floor))) for label in actor_labels],
                dtype=float,
            )
        else:
            strategic = uniform.copy()

        if public_mapping is not None and strategic_mapping is not None and public_mapping != strategic_mapping:
            public = np.asarray(
                [max(floor, float(public_mapping.get(label, floor))) for label in actor_labels],
                dtype=float,
            )
        elif public_mapping is not None or strategic_mapping is not None:
            # Synthesize a genuinely distinct L1 public-consensus component strictly
            # from ``self.public_space`` marginals so focal secrets never leak into L1.
            pub_probs = _world_probabilities(self.public_space)
            if self.public_space is space or (
                tuple(self.public_space.entities) == tuple(space.entities)
                and tuple(self.public_space.labels) == tuple(space.labels)
                and self.public_space.label_matrix.shape == space.label_matrix.shape
                and np.array_equal(self.public_space.label_matrix, space.label_matrix)
            ):
                pub_component = strategic
            else:
                pub_column = self.public_space.entities.index(actor_id)
                pub_labels = [
                    self.public_space.labels[int(label_index)]
                    for label_index in self.public_space.label_matrix[:, pub_column]
                ]
                source_map = (
                    strategic_mapping
                    if strategic_mapping is not None
                    else public_mapping
                )
                assert source_map is not None
                pub_component = np.asarray(
                    [max(floor, float(source_map.get(label, floor))) for label in pub_labels],
                    dtype=float,
                )
            mean_lik = (
                float(np.sum(pub_probs * pub_component))
                if float(pub_probs.sum()) > 0.0
                else float(np.mean(pub_component))
            )
            public = 0.5 * mean_lik + 0.5 * strategic
        else:
            public = uniform.copy()

        return uniform, public, strategic

    def _prior_weights(
        self,
        state: ActorBeliefState,
        mixture_decay: float,
    ) -> tuple[float, float, float]:
        decay = clamp(mixture_decay, 0.0, 0.50)
        w0, w1, w2 = state.mixture_weights
        if decay <= 0.0:
            return w0, w1, w2
        prior0, prior1, prior2 = self._normalized_prior
        return (
            (1.0 - decay) * w0 + decay * prior0,
            (1.0 - decay) * w1 + decay * prior1,
            (1.0 - decay) * w2 + decay * prior2,
        )

    def _tempered_mixture(
        self,
        observation: ActionObservation,
        space: ConstraintSpace,
        state: ActorBeliefState,
        modulation: _Modulation,
    ) -> np.ndarray:
        uniform, public, strategic = self._raw_components(observation, space)
        sharpness = modulation.evidence_sharpness
        strategic_bias = modulation.strategic_bias
        noise_blend = modulation.noise_blend
        if modulation.label_multipliers:
            actor_column = space.entities.index(observation.actor_id)
            actor_labels = [
                str(space.labels[int(label_index)])
                for label_index in space.label_matrix[:, actor_column]
            ]
            multipliers = np.asarray(
                [
                    modulation.label_multipliers.get(label, 1.0)
                    for label in actor_labels
                ],
                dtype=float,
            )
            if multipliers.size and not bool(np.all(multipliers == multipliers[0])):
                tilted = strategic * multipliers
                finite = np.isfinite(space.log_weights)
                if not bool(finite.any()):
                    finite = np.ones(space.log_weights.shape, dtype=bool)
                mean_strategic = float(np.mean(strategic[finite]))
                mean_tilted = float(np.mean(tilted[finite]))
                if (
                    mean_strategic > 0.0
                    and mean_tilted > 0.0
                    and math.isfinite(mean_tilted)
                ):
                    strategic = np.maximum(
                        self.likelihood_floor,
                        tilted * (mean_strategic / mean_tilted),
                    )
        w0, w1, w2 = self._prior_weights(state, modulation.mixture_decay)
        w2_tilted = w2 * strategic_bias
        w_total = w0 + w1 + w2_tilted
        if w_total > 0.0 and math.isfinite(w_total):
            n0, n1, n2 = w0 / w_total, w1 / w_total, w2_tilted / w_total
        else:
            n0, n1, n2 = w0, w1, w2
        raw_mix = n0 * uniform + n1 * public + n2 * strategic
        blended = (1.0 - noise_blend) * raw_mix + noise_blend * uniform
        safe = np.maximum(blended, self.likelihood_floor)
        if abs(sharpness - 1.0) <= 1e-12:
            return safe
        return np.power(safe, sharpness)

    def _update_actor_state_from_space(
        self,
        observation: ActionObservation,
        space: ConstraintSpace,
        *,
        states: dict[str, ActorBeliefState] | None = None,
        mixture_decay: float = 0.0,
    ) -> ActorBeliefState:
        """Updates online actor mixture weights using strictly normalized Bayesian evidences."""
        target_states = self._states if states is None else states
        state = self._ensure_actor_in(target_states, observation.actor_id)
        uniform, public, strategic = self._raw_components(observation, space)
        probabilities = _world_probabilities(space)
        evidences = np.asarray(
            [
                float(np.sum(probabilities * component))
                for component in (uniform, public, strategic)
            ],
            dtype=float,
        )
        old_weights = np.asarray(
            self._prior_weights(state, mixture_decay), dtype=float
        )
        updated = old_weights * evidences
        total = float(updated.sum())
        if not math.isfinite(total) or total <= 0.0:
            updated = old_weights
        else:
            updated = updated / total
        successes = state.approval_successes
        failures = state.approval_failures
        if observation.approval is not None:
            if observation.approval:
                successes += 1
            else:
                failures += 1
        prior_a, prior_b = self.approval_prior
        alpha = (prior_a + successes) / (prior_a + prior_b + successes + failures)
        new_state = ActorBeliefState(
            mixture_weights=(float(updated[0]), float(updated[1]), float(updated[2])),
            alpha=float(alpha),
            approval_successes=successes,
            approval_failures=failures,
        )
        target_states[observation.actor_id] = new_state
        return new_state

    # -- Public / private updates ---------------------------------------
    def preview_public(self, observation: ActionObservation) -> ConstraintSpace:
        """Returns the public space after a hypothetical public observation."""
        if not observation.public:
            raise ValueError("preview_public requires a public observation")
        candidate = self.public_space.copy()
        if self._should_skip_update(observation):
            return candidate
        state = self._ensure_actor_in(dict(self._public_states), observation.actor_id)
        modulation = self._modulate(
            observation,
            candidate,
            space_kind="public",
            observer_id="public",
            ledger=self._public_ledger,
            is_preview=True,
        )
        likelihoods = self._tempered_mixture(observation, candidate, state, modulation)
        candidate.apply_world_likelihoods(likelihoods, likelihood_floor=self.likelihood_floor)
        return candidate

    def public_shift(self, observation: ActionObservation) -> float:
        """Total-variation public belief shift caused by a public action."""
        if not observation.public:
            return 0.0
        before = self.public_space.marginals()
        preview = self.preview_public(observation)
        return belief_shift(before, preview.marginals())

    def self_exposure_shift(self, observation: ActionObservation) -> float:
        """Public anomaly shift plus non-negative self-role disclosure toward focal belief."""
        if not observation.public:
            return 0.0
        before = self.public_space.marginals()
        preview = self.preview_public(observation)
        after = preview.marginals()
        table_shift = belief_shift(before, after)
        actor = observation.actor_id
        focal_actor = self.focal_space.marginals().get(actor)
        before_actor = before.get(actor)
        after_actor = after.get(actor)
        if not focal_actor or not before_actor or not after_actor:
            return table_shift
        target_labels = (
            set(observation.exposure_labels)
            if observation.exposure_labels is not None
            else (set(focal_actor) | set(before_actor) | set(after_actor))
        )
        self_disclosure = sum(
            max(0.0, float(focal_actor.get(label, 0.0)))
            * max(
                0.0,
                float(after_actor.get(label, 0.0))
                - float(before_actor.get(label, 0.0)),
            )
            for label in target_labels
        )
        return table_shift + self_disclosure

    def preview_space(
        self, space_id: str, observation: ActionObservation
    ) -> ConstraintSpace:
        """Returns a copy of ``space_id`` after a hypothetical observation."""
        key = str(space_id)
        if key == "public":
            return self.preview_public(observation)
        managed = self._group_spaces.get(key)
        if managed is None:
            raise KeyError(f"unknown group space {space_id!r}")
        candidate = managed.space.copy()
        if self._should_skip_update(observation):
            return candidate
        state = self._ensure_actor_in(dict(managed.states), observation.actor_id)
        modulation = self._modulate(
            observation,
            candidate,
            space_kind="group",
            observer_id=managed.spec.space_id,
            ledger=managed.ledger,
            is_preview=True,
        )
        likelihoods = self._tempered_mixture(observation, candidate, state, modulation)
        candidate.apply_world_likelihoods(likelihoods, likelihood_floor=self.likelihood_floor)
        return candidate

    def space_shift(self, space_id: str, observation: ActionObservation) -> float:
        """Total-variation belief shift on ``space_id`` caused by ``observation``."""
        key = str(space_id)
        if key == "public":
            return self.public_shift(observation)
        managed = self._group_spaces.get(key)
        if managed is None:
            raise KeyError(f"unknown group space {space_id!r}")
        before = managed.space.marginals()
        preview = self.preview_space(key, observation)
        return belief_shift(before, preview.marginals())

    def space_exposure_shift(
        self, space_id: str, observation: ActionObservation
    ) -> float:
        """Anomaly shift on ``space_id`` plus self-role disclosure toward focal belief."""
        key = str(space_id)
        if key == "public":
            return self.self_exposure_shift(observation)
        managed = self._group_spaces.get(key)
        if managed is None:
            raise KeyError(f"unknown group space {space_id!r}")
        before = managed.space.marginals()
        preview = self.preview_space(key, observation)
        after = preview.marginals()
        table_shift = belief_shift(before, after)
        actor = observation.actor_id
        focal_actor = self.focal_space.marginals().get(actor)
        before_actor = before.get(actor)
        after_actor = after.get(actor)
        if not focal_actor or not before_actor or not after_actor:
            return table_shift
        target_labels = (
            set(observation.exposure_labels)
            if observation.exposure_labels is not None
            else (set(focal_actor) | set(before_actor) | set(after_actor))
        )
        self_disclosure = sum(
            max(0.0, float(focal_actor.get(label, 0.0)))
            * max(
                0.0,
                float(after_actor.get(label, 0.0))
                - float(before_actor.get(label, 0.0)),
            )
            for label in target_labels
        )
        return table_shift + self_disclosure

    def breach_rates(self) -> dict[str, float]:
        """Per-actor breach rate over observed public + bilateral actions in [0, 1]."""
        actors = set(self._focal_ledger.actor_totals) | set(
            self._focal_ledger.actor_breaches
        )
        return {
            actor: clamp(
                float(self._focal_ledger.actor_breaches.get(actor, 0))
                / float(max(1, self._focal_ledger.actor_totals.get(actor, 0))),
                0.0,
                1.0,
            )
            for actor in actors
        }

    def clear_recent_breaches(self) -> None:
        """Clears transient per-batch breach flags after observation ingestion."""
        self._recent_breach_actors.clear()

    def record_breach(self, actor_id: str) -> None:
        """Records an observed opponent commitment breach for modulation telemetry."""
        actor = str(actor_id)
        self._recent_breach_actors.add(actor)
        self._public_ledger.record_breach(actor)
        self._focal_ledger.record_breach(actor)
        for managed in self._group_spaces.values():
            managed.ledger.record_breach(actor)

    def apply_op(
        self,
        op: BeliefUpdateOp,
        *,
        event_scope: str,
        event_group: tuple[str, ...] = (),
        recent_breach_actors: frozenset[str] = frozenset(),
    ) -> bool:
        """Dispatches a typed BeliefUpdateOp into the matching belief update."""
        prev_recent = set(self._recent_breach_actors)
        if recent_breach_actors:
            self._recent_breach_actors = prev_recent | {
                str(actor) for actor in recent_breach_actors
            }
        try:
            if isinstance(op, ActionLikelihoodOp):
                if event_scope == "public":
                    is_public = op.scope == "public"
                    group_members = () if is_public else tuple(op.group_members)
                else:
                    is_public = False
                    group_members = tuple(event_group) or tuple(op.group_members)
                observation = ActionObservation(
                    actor_id=str(op.actor_id),
                    action=str(op.action),
                    legal_actions=tuple(str(action) for action in op.legal_actions),
                    public_label_likelihoods=op.public_label_likelihoods,
                    strategic_label_likelihoods=op.strategic_label_likelihoods,
                    condition_entities=op.condition_entities,
                    condition_labels=op.condition_labels,
                    conditioned_label_likelihoods=op.conditioned_label_likelihoods,
                    approval=op.approval,
                    exposure_labels=op.exposure_labels,
                    domain_context=dict(op.domain_context),
                    public=is_public,
                    group_members=() if is_public else group_members,
                    force_likelihood_update=op.force_likelihood_update,
                )
                self.observe(observation)
                return True
            if isinstance(op, SubsetConstraintOp):
                constraint = SubsetCountConstraint(
                    entities=frozenset(str(entity) for entity in op.entities),
                    target_labels=frozenset(str(label) for label in op.target_labels),
                    min_count=int(op.min_count),
                    max_count=None if op.max_count is None else int(op.max_count),
                    reason=str(op.reason),
                )
                return bool(
                    self.apply_constraint(
                        constraint,
                        scope=event_scope,
                        group_members=event_group,
                        prune_dead_worlds=True,
                    )
                )
            if isinstance(op, SubsetCountLikelihoodOp):
                return bool(
                    self.apply_subset_likelihood(
                        list(op.entities),
                        list(op.target_labels),
                        observed_count=int(op.observed_count),
                        event_rate=float(op.event_rate),
                        scope=event_scope,
                        group_members=event_group,
                    )
                )
            if isinstance(op, MarkovTransitionOp):
                return bool(
                    self.apply_markov_transition(
                        transition_matrix=op.transition_matrix,
                        drift_rate=float(op.drift_rate),
                        entity_transitions=op.entity_transitions,
                        stationary_entities=op.stationary_entities,
                        focal_stationary_entities=op.focal_stationary_entities,
                        scope=event_scope,
                        group_members=event_group,
                        preserve_eliminated=bool(op.preserve_eliminated),
                    )
                )
            if isinstance(op, RelationalClaimOp):
                return bool(
                    self.apply_relational_claim(
                        op,
                        event_scope=event_scope,
                        event_group=event_group,
                    )
                )
            if isinstance(op, CommitmentObservedOp):
                return False
            return False
        finally:
            self._recent_breach_actors = prev_recent

    def observe(self, observation: ActionObservation) -> ActorBeliefState:
        """Updates public, matching group, and focal spaces according to visibility."""
        if self._should_skip_update(observation):
            return self._ensure_actor(observation.actor_id)
        try:
            focal_state = self._ensure_actor(observation.actor_id)
            focal_payload = self._modulation_payload(
                observation,
                self.focal_space,
                space_kind="focal",
                observer_id=self.focal_id,
                ledger=self._focal_ledger,
            )
            focal_mod = self._modulate(
                observation,
                self.focal_space,
                space_kind="focal",
                observer_id=self.focal_id,
                ledger=self._focal_ledger,
                payload=focal_payload,
            )
            if len(self._modulation_records) < self._max_captured_modulations:
                self._modulation_records.append(
                    {
                        "actor_id": str(observation.actor_id),
                        "payload": dict(focal_payload),
                        "labels": list(focal_payload.get("labels", ())),
                        "label_likelihoods": dict(focal_payload.get("label_likelihoods", {})),
                        "legal_action_count": max(1, len(observation.legal_actions)),
                        "step": int(self._features_calls),
                        "prior_before": dict(focal_payload.get("actor_prior", {})),
                    }
                )
            prior_focal = self.focal_space.copy()
            focal_likelihoods = self._tempered_mixture(
                observation, self.focal_space, focal_state, focal_mod
            )
            new_state = self._update_actor_state_from_space(
                observation, prior_focal, mixture_decay=focal_mod.mixture_decay
            )
            if observation.public:
                pub_state = self._ensure_actor_in(self._public_states, observation.actor_id)
                pub_mod = self._modulate(
                    observation,
                    self.public_space,
                    space_kind="public",
                    observer_id="public",
                    ledger=self._public_ledger,
                )
                prior_pub = self.public_space.copy()
                public_likelihoods = self._tempered_mixture(
                    observation, self.public_space, pub_state, pub_mod
                )
                self._update_actor_state_from_space(
                    observation,
                    prior_pub,
                    states=self._public_states,
                    mixture_decay=pub_mod.mixture_decay,
                )
                self.public_space.apply_world_likelihoods(
                    public_likelihoods, likelihood_floor=self.likelihood_floor
                )
                self._public_ledger.record(observation.actor_id, observation.action)
            obs_scope = (
                "public"
                if observation.public
                else ("group" if observation.group_members else "chain")
            )
            for managed in self._group_spaces.values():
                if not _space_receives_scope(
                    managed.spec,
                    scope=obs_scope,
                    group_members=observation.group_members,
                ):
                    continue
                grp_state = self._ensure_actor_in(managed.states, observation.actor_id)
                grp_mod = self._modulate(
                    observation,
                    managed.space,
                    space_kind="group",
                    observer_id=managed.spec.space_id,
                    ledger=managed.ledger,
                )
                prior_grp = managed.space.copy()
                grp_likelihoods = self._tempered_mixture(
                    observation, managed.space, grp_state, grp_mod
                )
                self._update_actor_state_from_space(
                    observation,
                    prior_grp,
                    states=managed.states,
                    mixture_decay=grp_mod.mixture_decay,
                )
                managed.space.apply_world_likelihoods(
                    grp_likelihoods, likelihood_floor=self.likelihood_floor
                )
                managed.ledger.record(observation.actor_id, observation.action)
            self.focal_space.apply_world_likelihoods(
                focal_likelihoods, likelihood_floor=self.likelihood_floor
            )
            self._focal_ledger.record(observation.actor_id, observation.action)
            return new_state
        finally:
            self._recent_breach_actors.clear()

    def observe_public(self, observation: ActionObservation) -> ActorBeliefState:
        if not observation.public:
            raise ValueError("observe_public requires observation.public=True")
        return self.observe(observation)

    def observe_private(self, observation: ActionObservation) -> ActorBeliefState:
        if observation.public:
            raise ValueError("observe_private requires observation.public=False")
        return self.observe(observation)

    def observe_private_constraint(self, constraint: SubsetCountConstraint) -> bool:
        """Adds a hard cardinality constraint to the focal space only."""
        return bool(self.focal_space.add_constraint(constraint))

    @staticmethod
    def _prune_space_if_needed(space: ConstraintSpace) -> ConstraintSpace:
        if space.conflict_detected:
            return space
        mask = np.isfinite(space.log_weights)
        if bool(mask.all()):
            return space
        try:
            return space.conditioned_on_mask(mask)
        except ValueError:
            return space

    def apply_constraint(
        self,
        constraint: SubsetCountConstraint,
        *,
        scope: str = "public",
        group_members: Collection[str] = (),
        prune_dead_worlds: bool = True,
    ) -> bool:
        """Applies a hard SubsetCountConstraint across all spaces matching ``scope``."""
        applied = False
        clean_scope = str(scope)
        if clean_scope == "public" and not self.public_space.conflict_detected:
            try:
                if self.public_space.add_constraint(constraint):
                    applied = True
                    self._public_claim_ledger.decay_table_counts()
                    if prune_dead_worlds:
                        self.public_space = self._prune_space_if_needed(self.public_space)
            except (KeyError, ValueError):
                pass
        for managed in self._group_spaces.values():
            if not _space_receives_scope(
                managed.spec, scope=clean_scope, group_members=group_members
            ):
                continue
            if managed.space.conflict_detected:
                continue
            try:
                if managed.space.add_constraint(constraint):
                    applied = True
                    managed.claim_ledger.decay_table_counts()
                    if prune_dead_worlds:
                        managed.space = self._prune_space_if_needed(managed.space)
            except (KeyError, ValueError):
                continue
        if not self.focal_space.conflict_detected:
            try:
                if self.focal_space.add_constraint(constraint):
                    applied = True
                    self._focal_claim_ledger.decay_table_counts()
                    if prune_dead_worlds:
                        self.focal_space = self._prune_space_if_needed(self.focal_space)
            except (KeyError, ValueError):
                pass
        return applied

    def apply_subset_likelihood(
        self,
        entities: Sequence[str],
        target_labels: Sequence[str],
        *,
        observed_count: int,
        event_rate: float = 0.75,
        scope: str = "public",
        group_members: Collection[str] = (),
    ) -> bool:
        """Applies binomial subset-count likelihoods across all spaces matching ``scope``."""
        clean_entities = [str(item) for item in entities if str(item)]
        clean_labels = [str(item) for item in target_labels if str(item)]
        if not clean_entities or not clean_labels:
            return False
        observed = max(0, int(observed_count))
        rate = max(0.01, min(0.99, float(event_rate)))
        clean_scope = str(scope)
        targets: list[tuple[ConstraintSpace, _ClaimHistoryLedger]] = []
        if clean_scope == "public":
            targets.append((self.public_space, self._public_claim_ledger))
        for managed in self._group_spaces.values():
            if _space_receives_scope(
                managed.spec, scope=clean_scope, group_members=group_members
            ):
                targets.append((managed.space, managed.claim_ledger))
        targets.append((self.focal_space, self._focal_claim_ledger))

        applied = False
        for space, claim_ledger in targets:
            if space.conflict_detected:
                continue
            known_cols = [
                space.entities.index(entity)
                for entity in clean_entities
                if entity in space.entities
            ]
            known_label_indices = [
                space.labels.index(label)
                for label in clean_labels
                if label in space.labels
            ]
            if not known_cols or not known_label_indices:
                continue
            counts = np.isin(
                space.label_matrix[:, known_cols], known_label_indices
            ).sum(axis=1)
            likelihoods = np.asarray(
                [
                    0.0
                    if int(c) < observed
                    else (
                        math.comb(int(c), observed)
                        * (rate**observed)
                        * ((1.0 - rate) ** (int(c) - observed))
                    )
                    for c in counts
                ],
                dtype=float,
            )
            if not bool(np.any(likelihoods > 0.0)):
                continue
            try:
                space.apply_world_likelihoods(
                    likelihoods, likelihood_floor=self.likelihood_floor
                )
                claim_ledger.decay_table_counts()
                applied = True
            except (KeyError, ValueError):
                continue
        return applied

    # -- Relational claim updates & zero-LLM utterance preview ----------
    def _relational_claim_likelihoods(
        self,
        op: RelationalClaimOp,
        space: ConstraintSpace,
        *,
        p_pub_match: float,
        is_preview: bool = False,
    ) -> np.ndarray | None:
        """Builds exact ``(W,)`` speaker x target likelihood vector for ``op``."""
        if (
            op.speaker_id not in space.entities
            or op.target_id not in space.entities
            or not op.target_labels
        ):
            return None
        target_label_ids = [
            space.labels.index(label)
            for label in op.target_labels
            if label in space.labels
        ]
        if not target_label_ids:
            return None
        floor = self.likelihood_floor
        source_likelihoods = (
            op.informed_likelihoods
            if (is_preview or not op.online_informed_likelihoods)
            else op.online_informed_likelihoods
        )
        uninformed = set(op.uninformed_speaker_labels)
        informed_pairs = [
            (max(floor, float(pair[0])), max(floor, float(pair[1])))
            for label, pair in source_likelihoods.items()
            if label not in uninformed and label in space.labels
        ]
        # Anchor uninformed speakers to the truth-aligned informed likelihood
        # (``p_pos > p_neg``) marginalized over ``self.public_space`` so that:
        # 1. Publicly known targets produce zero spurious exposure for informed
        #    speakers (``p_pub_match = 1 -> uninf_val = mean_pos``).
        # 2. Costless claims from uninformed speakers never leak or hallucinate
        #    private target evidence (constant across target latent labels).
        aligned_pairs = [(p, n) for p, n in informed_pairs if p > n]
        anchor_pairs = aligned_pairs if aligned_pairs else informed_pairs
        if anchor_pairs:
            mean_pos = sum(p for p, _ in anchor_pairs) / float(len(anchor_pairs))
            mean_neg = sum(n for _, n in anchor_pairs) / float(len(anchor_pairs))
            uninf_val = max(
                floor, p_pub_match * mean_pos + (1.0 - p_pub_match) * mean_neg
            )
        else:
            uninf_val = 1.0
        lik_table = np.ones((len(space.labels), 2), dtype=float)
        for l_idx, label in enumerate(space.labels):
            if label in uninformed:
                lik_table[l_idx, 0] = uninf_val
                lik_table[l_idx, 1] = uninf_val
            elif label in source_likelihoods:
                p_pos, p_neg = source_likelihoods[label]
                lik_table[l_idx, 1] = max(floor, float(p_pos))
                lik_table[l_idx, 0] = max(floor, float(p_neg))
        speaker_col = space.entities.index(op.speaker_id)
        target_col = space.entities.index(op.target_id)
        speaker_label_ids = space.label_matrix[:, speaker_col]
        target_match = np.isin(
            space.label_matrix[:, target_col], target_label_ids
        ).astype(int)
        return np.maximum(floor, lik_table[speaker_label_ids, target_match])

    def apply_relational_claim(
        self,
        op: RelationalClaimOp,
        *,
        event_scope: str = "public",
        event_group: Collection[str] = (),
        gamma_self: float = 0.25,
        gamma_echo: float = 0.50,
        is_preview: bool = False,
    ) -> bool:
        """Applies a text-grounded RelationalClaimOp with echo and breach discounting."""
        if not is_preview and not self.enable_claim_updates:
            return False
        if not op.target_labels or op.speaker_id == op.target_id:
            return False
        if event_scope == "public" and op.scope == "public":
            effective_scope = "public"
            effective_group: tuple[str, ...] = ()
        else:
            effective_scope = "group" if (event_group or op.group_members) else "chain"
            effective_group = tuple(str(m) for m in (event_group or op.group_members))
        # Anchor uninformed speaker rates strictly to ``self.public_space`` so
        # focal secrets never leak into public or observer likelihood tables.
        try:
            if (
                op.target_id in self.public_space.entities
                and any(lbl in self.public_space.labels for lbl in op.target_labels)
            ):
                p_pub_match = float(
                    self.public_space.prob_subset_count(
                        (op.target_id,), op.target_labels, min_count=1
                    )
                )
            else:
                p_pub_match = 0.5
        except (KeyError, ValueError):
            p_pub_match = 0.5
        p_pub_match = clamp(p_pub_match, 0.0, 1.0)

        targets: list[tuple[ConstraintSpace, _ActionHistoryLedger, _ClaimHistoryLedger]] = []
        if effective_scope == "public":
            targets.append(
                (self.public_space, self._public_ledger, self._public_claim_ledger)
            )
        for managed in self._group_spaces.values():
            if _space_receives_scope(
                managed.spec, scope=effective_scope, group_members=effective_group
            ):
                targets.append((managed.space, managed.ledger, managed.claim_ledger))
        targets.append((self.focal_space, self._focal_ledger, self._focal_claim_ledger))

        applied = False
        floor = self.likelihood_floor
        g_self = clamp(float(gamma_self), 0.0, 1.0)
        g_echo = clamp(float(gamma_echo), 0.0, 1.0)
        for space, action_ledger, claim_ledger in targets:
            if space.conflict_detected:
                continue
            raw_lik = self._relational_claim_likelihoods(
                op, space, p_pub_match=p_pub_match, is_preview=is_preview
            )
            if raw_lik is None:
                continue
            k_self, k_echo = claim_ledger.counts(
                op.speaker_id, op.target_id, op.polarity
            )
            total_actions = max(1, int(action_ledger.actor_totals.get(op.speaker_id, 0)))
            breach_rate = clamp(
                float(action_ledger.actor_breaches.get(op.speaker_id, 0))
                / float(total_actions),
                0.0,
                1.0,
            )
            # Attenuate online listener updates by public novelty so repeating
            # publicly obvious facts after hard evidence barely moves posteriors.
            novelty = 1.0 if is_preview else clamp(1.0 - p_pub_match, 0.10, 1.0)
            weight = (g_self**k_self) * (g_echo**k_echo) * (1.0 - breach_rate) * novelty
            claim_ledger.record(op.speaker_id, op.target_id, op.polarity)
            if weight <= 1e-9:
                applied = True
                continue
            effective_lik = np.maximum(floor, np.exp(weight * np.log(raw_lik)))
            try:
                space.apply_world_likelihoods(
                    effective_lik, likelihood_floor=floor
                )
                applied = True
            except (KeyError, ValueError):
                continue
        return applied

    def _identification_risk(
        self,
        fragile_labels: Collection[str],
        observer_space_ids: Sequence[str],
    ) -> float:
        labels = tuple(str(lbl) for lbl in fragile_labels if str(lbl))
        if not labels:
            return 0.0
        focal_probs = self.focal_space.group_marginals(labels)
        denom = max(1.0, sum(max(0.0, float(v)) for v in focal_probs.values()))
        worst = 0.0
        for space_id in observer_space_ids:
            try:
                obs_probs = self.get_space(space_id).group_marginals(labels)
            except KeyError:
                continue
            risk = sum(
                max(0.0, float(focal_probs.get(entity, 0.0)))
                * max(0.0, float(obs_probs.get(entity, 0.0)))
                for entity in self.focal_space.entities
            ) / denom
            if risk > worst:
                worst = risk
        return clamp(worst, 0.0, 1.0)

    def preview_utterance(
        self,
        claims: Sequence[RelationalClaimOp],
        *,
        fragile_labels: Sequence[str] = (),
        audience_space: str = "public",
    ) -> UtterancePreview:
        """Zero-LLM hypothetical preview of emitting ``claims`` on a forked tracker."""
        forked = self.fork()
        aud_key = str(audience_space)
        try:
            forked.get_space(aud_key)
        except KeyError:
            aud_key = "public"
        adv_ids = forked.group_space_ids(role="adversary_observer")
        observer_ids = adv_ids if adv_ids else ("public",)
        before_aud_space = forked.get_space(aud_key)
        before_aud = before_aud_space.marginals()
        id_before = forked._identification_risk(fragile_labels, observer_ids)

        pre_target_probs: list[tuple[RelationalClaimOp, float]] = []
        plaus_values: list[float] = []
        for claim in claims:
            try:
                if (
                    claim.target_id in before_aud_space.entities
                    and any(
                        lbl in before_aud_space.labels for lbl in claim.target_labels
                    )
                ):
                    pre_prob = float(
                        before_aud_space.prob_subset_count(
                            (claim.target_id,), claim.target_labels, min_count=1
                        )
                    )
                    pre_target_probs.append((claim, pre_prob))
            except (KeyError, ValueError):
                pass
            try:
                if (
                    claim.target_id in forked.public_space.entities
                    and any(
                        lbl in forked.public_space.labels for lbl in claim.target_labels
                    )
                ):
                    plaus_values.append(
                        float(
                            forked.public_space.prob_subset_count(
                                (claim.target_id,), claim.target_labels, min_count=1
                            )
                        )
                    )
            except (KeyError, ValueError):
                pass

        for claim in claims:
            forked.apply_relational_claim(
                claim,
                event_scope=claim.scope,
                event_group=claim.group_members,
                is_preview=True,
            )

        after_aud_space = forked.get_space(aud_key)
        after_aud = after_aud_space.marginals()
        target_deltas: list[float] = []
        for claim, pre_prob in pre_target_probs:
            try:
                post_prob = float(
                    after_aud_space.prob_subset_count(
                        (claim.target_id,), claim.target_labels, min_count=1
                    )
                )
                target_deltas.append(post_prob - pre_prob)
            except (KeyError, ValueError):
                continue
        target_shift = (
            sum(target_deltas) / float(len(target_deltas)) if target_deltas else 0.0
        )
        id_after = forked._identification_risk(fragile_labels, observer_ids)
        pub_plaus = (
            sum(plaus_values) / float(len(plaus_values)) if plaus_values else 1.0
        )
        return UtterancePreview(
            audience_shift=float(belief_shift(before_aud, after_aud)),
            audience_alignment_delta=float(target_shift),
            public_plausibility=clamp(pub_plaus, 0.0, 1.0),
            identification_before=float(id_before),
            identification_after=float(id_after),
            identification_delta=float(id_after - id_before),
            space_id=observer_ids[0],
        )

    def appraise_speech_ops(
        self,
        ops: Sequence[BeliefUpdateOp],
        *,
        audience_space: str = "public",
        fragile_labels: Sequence[str] = (),
    ) -> SpeechEpistemicAppraisal:
        """Zero-LLM hypothetical appraisal of candidate speech ops on a forked tracker."""
        if not ops:
            return SpeechEpistemicAppraisal()

        action_ops = [op for op in ops if isinstance(op, ActionLikelihoodOp)]
        claim_ops = [op for op in ops if isinstance(op, RelationalClaimOp)]
        if not action_ops and not claim_ops:
            return SpeechEpistemicAppraisal()

        forked = self.fork()
        ally_ids = forked.group_space_ids(role="ally_audience")
        adv_ids = forked.group_space_ids(role="adversary_observer")

        ally_shift_samples: list[float] = []
        adv_exposure_total = 0.0
        pub_shift_total = 0.0
        for op in action_ops:
            is_public = op.scope == "public"
            op_group = () if is_public else tuple(op.group_members)
            obs = ActionObservation(
                actor_id=str(op.actor_id),
                action=str(op.action),
                legal_actions=tuple(str(action) for action in op.legal_actions),
                public_label_likelihoods=op.public_label_likelihoods,
                strategic_label_likelihoods=op.strategic_label_likelihoods,
                condition_entities=op.condition_entities,
                condition_labels=op.condition_labels,
                conditioned_label_likelihoods=op.conditioned_label_likelihoods,
                approval=op.approval,
                exposure_labels=op.exposure_labels,
                domain_context=dict(op.domain_context),
                public=is_public,
                group_members=op_group,
                force_likelihood_update=op.force_likelihood_update,
            )
            step_pub_shift = 0.0
            if is_public:
                step_pub_shift = float(forked.public_shift(obs))
                pub_shift_total += step_pub_shift
            step_ally_shifts = [
                float(forked.space_shift(space_id, obs))
                for space_id in ally_ids
                if _space_receives_scope(
                    forked.group_space_specs[space_id],
                    scope=op.scope,
                    group_members=op_group,
                )
            ]
            if step_ally_shifts:
                ally_shift = sum(step_ally_shifts) / float(len(step_ally_shifts))
                if is_public:
                    ally_shift = max(0.0, ally_shift - step_pub_shift)
                ally_shift_samples.append(ally_shift)
            step_adv_exposures = [
                float(forked.space_exposure_shift(space_id, obs))
                for space_id in adv_ids
                if _space_receives_scope(
                    forked.group_space_specs[space_id],
                    scope=op.scope,
                    group_members=op_group,
                )
            ]
            if step_adv_exposures:
                adv_exposure_total += max(step_adv_exposures)
            elif is_public:
                adv_exposure_total += float(forked.self_exposure_shift(obs))
            forked.observe(obs)

        claim_alignment = 0.0
        id_delta = 0.0
        if claim_ops:
            preview = forked.preview_utterance(
                claim_ops,
                fragile_labels=fragile_labels,
                audience_space=audience_space,
            )
            claim_alignment = float(preview.audience_alignment_delta)
            id_delta = float(preview.identification_delta)

        ally_total = (
            (sum(ally_shift_samples) / float(len(ally_shift_samples)))
            if ally_shift_samples
            else 0.0
        ) + claim_alignment
        adv_total = adv_exposure_total + max(0.0, id_delta)
        return SpeechEpistemicAppraisal(
            ally_alignment=float(ally_total),
            adversary_exposure=float(adv_total),
            public_shift=float(pub_shift_total),
            identification_delta=float(id_delta),
        )

    def apply_markov_transition(
        self,
        transition_matrix: (
            Sequence[Sequence[float]] | np.ndarray | Mapping[str, Mapping[str, float]] | None
        ) = None,
        *,
        drift_rate: float = 0.0,
        entity_transitions: (
            Mapping[
                str,
                Sequence[Sequence[float]]
                | np.ndarray
                | Mapping[str, Mapping[str, float]],
            ]
            | None
        ) = None,
        stationary_entities: Collection[str] = (),
        focal_stationary_entities: Collection[str] | None = None,
        scope: str = "public",
        group_members: Collection[str] = (),
        preserve_eliminated: bool = True,
    ) -> bool:
        """Propagates matching belief spaces through a Markovian transition kernel."""
        clean_scope = str(scope)
        base_stationary = frozenset(str(item) for item in stationary_entities if str(item))
        focal_stationary = (
            base_stationary
            if focal_stationary_entities is None
            else (
                base_stationary
                | frozenset(str(item) for item in focal_stationary_entities if str(item))
            )
        )
        applied = False
        if clean_scope == "public" and not self.public_space.conflict_detected:
            applied = (
                bool(
                    self.public_space.apply_markov_transition(
                        transition_matrix,
                        drift_rate=drift_rate,
                        entity_transitions=entity_transitions,
                        stationary_entities=base_stationary,
                        preserve_eliminated=preserve_eliminated,
                    )
                )
                or applied
            )
        for managed in self._group_spaces.values():
            if not _space_receives_scope(
                managed.spec, scope=clean_scope, group_members=group_members
            ):
                continue
            if managed.space.conflict_detected:
                continue
            applied = (
                bool(
                    managed.space.apply_markov_transition(
                        transition_matrix,
                        drift_rate=drift_rate,
                        entity_transitions=entity_transitions,
                        stationary_entities=base_stationary,
                        preserve_eliminated=preserve_eliminated,
                    )
                )
                or applied
            )
        if not self.focal_space.conflict_detected:
            applied = (
                bool(
                    self.focal_space.apply_markov_transition(
                        transition_matrix,
                        drift_rate=drift_rate,
                        entity_transitions=entity_transitions,
                        stationary_entities=focal_stationary,
                        preserve_eliminated=preserve_eliminated,
                    )
                )
                or applied
            )
        return applied

    def observe_private_labels(
        self, entity_id: str, label_likelihoods: Mapping[str, float]
    ) -> bool:
        """Applies a private per-label likelihood to the focal space only."""
        return bool(
            self.focal_space.apply_entity_likelihoods(
                entity_id,
                {str(label): float(value) for label, value in label_likelihoods.items()},
                likelihood_floor=self.likelihood_floor,
            )
        )

    def action_bayes_factor(
        self,
        observation: ActionObservation,
        *,
        positive_labels: Collection[str],
        negative_labels: Collection[str],
        space: str = "focal",
    ) -> float:
        """Likelihood ratio for two sets of actor labels on one observation."""
        target_space = self.get_space(space)
        if space == "focal":
            state = self._ensure_actor(observation.actor_id)
            mod = self._modulate(
                observation,
                target_space,
                space_kind="focal",
                observer_id=self.focal_id,
                ledger=self._focal_ledger,
                is_preview=True,
            )
        elif space == "public":
            state = self._ensure_actor_in(dict(self._public_states), observation.actor_id)
            mod = self._modulate(
                observation,
                target_space,
                space_kind="public",
                observer_id="public",
                ledger=self._public_ledger,
                is_preview=True,
            )
        else:
            managed = self._group_spaces[str(space)]
            state = self._ensure_actor_in(dict(managed.states), observation.actor_id)
            mod = self._modulate(
                observation,
                target_space,
                space_kind="group",
                observer_id=managed.spec.space_id,
                ledger=managed.ledger,
                is_preview=True,
            )
        likelihoods = self._tempered_mixture(observation, target_space, state, mod)
        probabilities = _world_probabilities(target_space)
        column = target_space.entities.index(observation.actor_id)
        labels_column = target_space.label_matrix[:, column]
        label_names = np.asarray(target_space.labels, dtype=object)
        actor_labels = label_names[labels_column]
        positive = {str(label) for label in positive_labels}
        negative = {str(label) for label in negative_labels}
        positive_mask = np.isin(actor_labels, list(positive))
        negative_mask = np.isin(actor_labels, list(negative))
        positive_mass = float(np.sum(probabilities[positive_mask]))
        negative_mass = float(np.sum(probabilities[negative_mask]))
        if positive_mass <= 0.0 or negative_mass <= 0.0:
            raise ValueError("both label sets must have positive posterior mass")
        positive_mean = float(
            np.sum(probabilities[positive_mask] * likelihoods[positive_mask])
            / positive_mass
        )
        negative_mean = float(
            np.sum(probabilities[negative_mask] * likelihoods[negative_mask])
            / negative_mass
        )
        if negative_mean <= 0.0:
            return float("inf")
        return positive_mean / negative_mean

    # -- Calibration write-back and goal inversion ----------------------
    def write_role_credences(
        self,
        timeline: Any,
        *,
        step: int,
        relation_type: str = "inferred_role",
        observer_id: str | None = None,
        group_labels: Mapping[str, Collection[str]] | None = None,
    ) -> tuple[EpistemicUpdate, ...]:
        """Commits focal-space edge posteriors into the agent's timeline."""
        updates = tuple(
            self.focal_space.to_epistemic_updates(
                observer_id or self.focal_id,
                relation_type=relation_type,
                group_labels=group_labels,
            )
        )
        if updates:
            timeline.commit_step(step, delta=StepDelta(epistemic_updates=list(updates)))
        return updates

    def revise_trust_credences(
        self,
        timeline: Any,
        *,
        step: int,
        relation_type: str = "credence",
        observer_id: str | None = None,
    ) -> dict[str, float]:
        """Updates per-actor dyadic trust to the current approval propensity."""
        observer = observer_id or self.focal_id
        read_step = int(step)
        resolved = timeline.epistemics.resolve_pov([observer], at_step=read_step)
        current: dict[str, float] = {}
        for belief in resolved:
            if belief.target_type != "edge":
                continue
            raw = belief.believed_value
            if isinstance(raw, Mapping) and "credence" in raw:
                try:
                    current[str(belief.target_key)] = float(raw["credence"])
                except (TypeError, ValueError):
                    continue
        results: dict[str, float] = {}
        for actor, state in self._states.items():
            if actor == observer:
                continue
            key = edge_subject_key(observer, actor, relation_type)
            existing = current.get(key)
            target = min(0.999, max(0.001, state.alpha))
            if existing is None:
                ratio = 1.0
                default_credence = target
            else:
                clipped = min(0.999, max(0.001, existing))
                existing_odds = clipped / (1.0 - clipped)
                target_odds = target / (1.0 - target)
                ratio = target_odds / existing_odds
                default_credence = None
            results[actor] = revise_edge_credence(
                timeline,
                observer_id=observer,
                target_id=actor,
                relation_type=relation_type,
                likelihood_ratio=max(1e-6, ratio),
                default_credence=default_credence,
                apply=True,
                at_step=read_step,
                reason="heterogeneous behavioral filter update",
            )
        return results

    def maybe_infer_actor_goals(
        self,
        timeline: Any,
        actor_id: str,
        client: Any,
        *,
        candidate_hypotheses: Sequence[str] = (),
        entropy_threshold: float = 0.7,
        apply: bool = False,
        **kwargs: Any,
    ) -> GoalInferenceResult | None:
        """Runs POV-nested goal inversion on high-entropy dialogue turns."""
        if self._capacity_entropy(self.focal_space) < float(entropy_threshold):
            return None
        return infer_actor_goals(
            timeline,
            observer_id=self.focal_id,
            actor_id=actor_id,
            client=client,
            candidate_hypotheses=list(candidate_hypotheses),
            apply=apply,
            **kwargs,
        )

    def entropies(self) -> dict[str, float]:
        result = {
            "public": float(self._capacity_entropy(self.public_space)),
            "focal": float(self._capacity_entropy(self.focal_space)),
        }
        for space_id, managed in self._group_spaces.items():
            result[space_id] = float(self._capacity_entropy(managed.space))
        return result

    def posterior(self, space: str = "focal") -> dict[str, dict[str, float]]:
        return self.get_space(space).marginals()


__all__ = [
    "ActionObservation",
    "ActorBeliefState",
    "GroupSpaceKind",
    "GroupSpaceMode",
    "GroupSpaceRole",
    "GroupSpaceSpec",
    "HeterogeneousBeliefTracker",
    "SpeechEpistemicAppraisal",
    "TrackerBeliefView",
    "TrackerSnapshot",
    "UtterancePreview",
    "VALID_GROUP_SPACE_MODES",
    "belief_shift",
    "normalize_group_space_mode",
]
