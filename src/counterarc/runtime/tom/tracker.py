"""Unified multi-space heterogeneous Theory-of-Mind belief tracker.

Every belief space (``"public"``, ``"focal"``, and auxiliary subgroup spaces)
is managed uniformly via :class:`ManagedBeliefSpace`, encoding all visibility,
anchor-snapshotting, OPE-capture, stationary-entity, and preview rules
explicitly.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from canonarc.models import EpistemicUpdate, StepDelta
from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.core.bayesian import update_actor_mixture_weights
from counterarc.core.channels import ObservationScope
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
from counterarc.core.genome import SlotRole
from counterarc.core.sandbox import SandboxedSlotRunner, clamp, safe_float, saturate
from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA

from .space_backend import apply_markov_transition as _apply_markov_to_space
from .space_backend import apply_subset_likelihood as _apply_subset_to_space
from .space_backend import (
    belief_shift,
    conditioned_lookup,
    distributions_equal,
    intrinsic_diagnosticity,
    prune_space_if_needed,
    raw_likelihood_components,
    tempered_space_likelihoods,
    world_probabilities,
)
from .speech_appraiser import (
    SpeechEpistemicAppraisal,
    UtterancePreview,
)
from .speech_appraiser import appraise_speech_ops as _appraise_speech_ops
from .speech_appraiser import preview_utterance as _preview_utterance

SpaceKind = Literal["public", "focal", "group"]


@dataclass(frozen=True, slots=True)
class ActorBeliefState:
    """Online per-actor behavioral mixture and approval propensity."""

    mixture_weights: tuple[float, float, float]
    alpha: float
    approval_successes: int = 0
    approval_failures: int = 0


@dataclass(frozen=True, slots=True)
class _Modulation:
    """Clamped, finite Core modulation parameters returned by the genome slot."""

    evidence_sharpness: float
    strategic_bias: float
    noise_blend: float
    mixture_decay: float = 0.0
    label_multipliers: Mapping[str, float] = field(default_factory=dict)


class _ActionHistoryLedger:
    """Rolling per-space action counts, breach counts, and commitment tallies."""

    def __init__(
        self,
        *,
        actor_counts: dict[str, dict[str, int]] | None = None,
        actor_totals: dict[str, int] | None = None,
        table_counts: dict[str, int] | None = None,
        table_total: int = 0,
        last_actor_action: dict[str, str] | None = None,
        last_table_action: str | None = None,
        actor_breaches: dict[str, int] | None = None,
        actor_commitments: dict[str, int] | None = None,
    ) -> None:
        self.actor_counts: dict[str, dict[str, int]] = (
            {a: dict(c) for a, c in actor_counts.items()} if actor_counts else {}
        )
        self.actor_totals: dict[str, int] = dict(actor_totals) if actor_totals else {}
        self.table_counts: dict[str, int] = dict(table_counts) if table_counts else {}
        self.table_total: int = int(table_total)
        self.last_actor_action: dict[str, str] = (
            dict(last_actor_action) if last_actor_action else {}
        )
        self.last_table_action: str | None = last_table_action
        self.actor_breaches: dict[str, int] = (
            dict(actor_breaches) if actor_breaches else {}
        )
        self.actor_commitments: dict[str, int] = (
            dict(actor_commitments) if actor_commitments else {}
        )

    def record_breach(self, actor_id: str) -> None:
        actor = str(actor_id)
        self.actor_breaches[actor] = self.actor_breaches.get(actor, 0) + 1

    def record_commitment(self, actor_id: str, count: int = 1) -> None:
        actor = str(actor_id)
        self.actor_commitments[actor] = self.actor_commitments.get(actor, 0) + max(
            1, int(count)
        )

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
            actor_counts=self.actor_counts,
            actor_totals=self.actor_totals,
            table_counts=self.table_counts,
            table_total=self.table_total,
            last_actor_action=self.last_actor_action,
            last_table_action=self.last_table_action,
            actor_breaches=self.actor_breaches,
            actor_commitments=self.actor_commitments,
        )


class _ClaimHistoryLedger:
    """Rolling per-space cheap-talk claim counts for echo-chamber discounting."""

    def __init__(
        self,
        *,
        speaker_target_counts: dict[tuple[str, str, str], int] | None = None,
        table_target_counts: dict[tuple[str, str], int] | None = None,
    ) -> None:
        self.speaker_target_counts: dict[tuple[str, str, str], int] = (
            dict(speaker_target_counts) if speaker_target_counts else {}
        )
        self.table_target_counts: dict[tuple[str, str], int] = (
            dict(table_target_counts) if table_target_counts else {}
        )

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
            speaker_target_counts=self.speaker_target_counts,
            table_target_counts=self.table_target_counts,
        )


class ManagedBeliefSpace:
    """Explicit runtime container for one belief space (public, focal, or group)."""

    def __init__(
        self,
        *,
        space_id: str,
        space_kind: SpaceKind,
        observer_id: str,
        space: ConstraintSpace,
        states: dict[str, ActorBeliefState],
        ledger: _ActionHistoryLedger | None = None,
        claim_ledger: _ClaimHistoryLedger | None = None,
        spec: GroupSpaceSpec | None = None,
    ) -> None:
        self.space_id = str(space_id)
        self.space_kind: SpaceKind = space_kind
        self.observer_id = str(observer_id)
        self.space = space
        self.states = states
        self.ledger = ledger if ledger is not None else _ActionHistoryLedger()
        self.claim_ledger = (
            claim_ledger if claim_ledger is not None else _ClaimHistoryLedger()
        )
        self.spec = spec
        self.members: frozenset[str] = spec.members if spec is not None else frozenset()
        self.allow_self_actor: bool = space_kind == "focal"
        self.capture_ope_records: bool = space_kind == "focal"
        self.include_focal_stationary: bool = space_kind == "focal"
        self.allow_preview: bool = space_kind != "focal"

    def receives(
        self,
        scope: ObservationScope | str,
        group_members: Collection[str] = (),
    ) -> bool:
        """Visibility rule deciding whether an event at ``scope`` reaches this space."""
        if self.space_kind == "focal":
            return True
        clean_scope = str(scope)
        if self.space_kind == "public":
            return clean_scope == "public"
        if clean_scope == "public":
            return True
        if clean_scope == "group":
            clean_group = {str(member) for member in group_members if str(member)}
            return bool(self.members) and self.members.issubset(clean_group)
        return False

    def copy(self) -> ManagedBeliefSpace:
        return ManagedBeliefSpace(
            space_id=self.space_id,
            space_kind=self.space_kind,
            observer_id=self.observer_id,
            space=self.space.copy(),
            states=dict(self.states),
            ledger=self.ledger.copy(),
            claim_ledger=self.claim_ledger.copy(),
            spec=self.spec,
        )


@dataclass(frozen=True, slots=True)
class TrackerSnapshot:
    """Exact copy of a :class:`HeterogeneousBeliefTracker`'s mutable state."""

    spaces: tuple[tuple[str, ManagedBeliefSpace], ...]
    initial_log_capacity: float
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


def _normalize_scope(raw_scope: str) -> ObservationScope:
    clean = str(raw_scope).strip().lower()
    if clean == "public":
        return "public"
    if clean == "group":
        return "group"
    return "chain"


class HeterogeneousBeliefTracker:
    """Exact multi-space tracker with L0/L1/L2 behavioral marginalization."""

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
        if focal_space is not None and tuple(public_space.labels) != tuple(
            focal_space.labels
        ):
            raise ValueError("public_space and focal_space must share labels")
        if focal_id not in public_space.entities:
            raise ValueError(f"focal_id {focal_id!r} is not in the constraint space")
        if likelihood_floor <= 0.0 or likelihood_floor > 1.0:
            raise ValueError("likelihood_floor must be in (0, 1]")
        if len(mixture_prior) != 3 or any(value < 0.0 for value in mixture_prior):
            raise ValueError("mixture_prior must contain three non-negative weights")
        if sum(mixture_prior) <= 0.0:
            raise ValueError("mixture_prior must have positive total mass")

        pub_copy = public_space.copy()
        foc_copy = (focal_space or public_space).copy()
        self._initial_log_capacity = math.log(max(2, pub_copy.support_size()))
        self.focal_id = str(focal_id)
        self.slot_runner = slot_runner
        self.likelihood_floor = float(likelihood_floor)
        self._recent_breach_actors: set[str] = set()
        self.approval_prior = (float(approval_prior[0]), float(approval_prior[1]))
        self._mixture_prior = (
            float(mixture_prior[0]),
            float(mixture_prior[1]),
            float(mixture_prior[2]),
        )
        prior_sum = sum(self._mixture_prior)
        self._normalized_prior: tuple[float, float, float] = (
            self._mixture_prior[0] / prior_sum,
            self._mixture_prior[1] / prior_sum,
            self._mixture_prior[2] / prior_sum,
        )
        self.enable_claim_updates: bool = bool(enable_claim_updates)
        candidate_actors = (
            tuple(str(actor) for actor in actor_ids)
            if actor_ids is not None
            else tuple(pub_copy.entities)
        )
        self._candidate_actors = candidate_actors
        self._spaces: dict[str, ManagedBeliefSpace] = {
            "public": ManagedBeliefSpace(
                space_id="public",
                space_kind="public",
                observer_id="public",
                space=pub_copy,
                states={
                    actor: self._initial_state(self._normalized_prior)
                    for actor in candidate_actors
                },
            ),
            "focal": ManagedBeliefSpace(
                space_id="focal",
                space_kind="focal",
                observer_id=self.focal_id,
                space=foc_copy,
                states={
                    actor: self._initial_state(self._normalized_prior)
                    for actor in candidate_actors
                },
            ),
        }
        self.group_space_mode: GroupSpaceMode = normalize_group_space_mode(
            group_space_mode
        )
        self._features_calls = 0
        self._modulation_records: list[dict[str, Any]] = []
        self._max_captured_modulations = 64
        for raw_spec in group_spaces:
            self.register_group_space(raw_spec)

    # -- Core accessors -------------------------------------------------
    @property
    def public_space(self) -> ConstraintSpace:
        return self._spaces["public"].space

    @public_space.setter
    def public_space(self, value: ConstraintSpace) -> None:
        self._spaces["public"].space = value

    @property
    def focal_space(self) -> ConstraintSpace:
        return self._spaces["focal"].space

    @focal_space.setter
    def focal_space(self, value: ConstraintSpace) -> None:
        self._spaces["focal"].space = value

    @property
    def initial_log_capacity(self) -> float:
        """Log support size of the initial public prior (entropy normalizer)."""
        return float(self._initial_log_capacity)

    @property
    def modulation_records(self) -> tuple[dict[str, Any], ...]:
        """Bounded raw focal belief-modulator replay records."""
        return tuple(dict(item) for item in self._modulation_records)

    def belief_view(self) -> TrackerBeliefView:
        """Returns a read-only seat-scoped projection of this tracker."""
        return TrackerBeliefView(self)

    def snapshot(self) -> TrackerSnapshot:
        """Captures an exact, isolated snapshot of all tracker spaces and ledgers."""
        return TrackerSnapshot(
            spaces=tuple(
                (space_id, managed.copy()) for space_id, managed in self._spaces.items()
            ),
            initial_log_capacity=float(self._initial_log_capacity),
            recent_breach_actors=frozenset(self._recent_breach_actors),
            features_calls=int(self._features_calls),
            candidate_actors=tuple(self._candidate_actors),
            modulation_records=tuple(dict(item) for item in self._modulation_records),
        )

    def restore(self, snap: TrackerSnapshot) -> None:
        """Restores all mutable tracker state from ``snap`` with fresh copies."""
        self._spaces = {
            space_id: managed.copy() for space_id, managed in snap.spaces
        }
        self._initial_log_capacity = float(snap.initial_log_capacity)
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
        return self._ensure_actor_in(self._spaces["focal"].states, actor_id)

    def _group_managed(self) -> dict[str, ManagedBeliefSpace]:
        return {
            sid: managed
            for sid, managed in self._spaces.items()
            if managed.space_kind == "group"
        }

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
            if distributions_equal(spec.space, self.public_space):
                return False
            if spec.kind == "own" and distributions_equal(spec.space, self.focal_space):
                return False
        self._spaces[spec.space_id] = ManagedBeliefSpace(
            space_id=spec.space_id,
            space_kind="group",
            observer_id=spec.space_id,
            space=spec.space.copy(),
            states={
                actor: self._initial_state(self._normalized_prior)
                for actor in self._candidate_actors
            },
            spec=spec,
        )
        return True

    @property
    def group_spaces(self) -> Mapping[str, ConstraintSpace]:
        return {
            sid: managed.space for sid, managed in self._group_managed().items()
        }

    @property
    def group_space_specs(self) -> Mapping[str, GroupSpaceSpec]:
        return {
            sid: managed.spec
            for sid, managed in self._group_managed().items()
            if managed.spec is not None
        }

    def group_space_ids(
        self,
        *,
        kind: GroupSpaceKind | None = None,
        role: GroupSpaceRole | None = None,
    ) -> tuple[str, ...]:
        return tuple(
            sid
            for sid, managed in self._group_managed().items()
            if managed.spec is not None
            and (kind is None or managed.spec.kind == kind)
            and (role is None or managed.spec.role == role)
        )

    def space_receives(
        self,
        space_id: str,
        scope: ObservationScope | str,
        group_members: Collection[str] = (),
    ) -> bool:
        """Returns whether ``space_id`` observes an event at ``scope``."""
        managed = self._spaces.get(str(space_id))
        if managed is None:
            raise KeyError(f"unknown belief space {space_id!r}")
        return managed.receives(scope, group_members)

    def group_actor_states(self, space_id: str) -> Mapping[str, ActorBeliefState]:
        managed = self._spaces.get(str(space_id))
        if managed is None or managed.space_kind != "group":
            raise KeyError(f"unknown group space {space_id!r}")
        return dict(managed.states)

    def get_space(self, space: str = "focal") -> ConstraintSpace:
        key = str(space)
        managed = self._spaces.get(key)
        if managed is None:
            raise KeyError(f"unknown belief space {space!r}")
        return managed.space

    @property
    def actor_states(self) -> Mapping[str, ActorBeliefState]:
        return dict(self._spaces["focal"].states)

    def mixture_weights(self, actor_id: str) -> tuple[float, float, float]:
        return self._ensure_actor(actor_id).mixture_weights

    def approval_propensity(self, actor_id: str) -> float:
        return self._ensure_actor(actor_id).alpha

    def commitment_counts(self, space: str = "focal") -> dict[str, int]:
        """Per-actor observed commitment count recorded on ``space``."""
        managed = self._spaces.get(str(space))
        if managed is None:
            raise KeyError(f"unknown belief space {space!r}")
        return dict(managed.ledger.actor_commitments)

    def claim_counts(
        self,
        speaker_id: str,
        target_id: str,
        polarity: str,
        *,
        space: str = "focal",
    ) -> tuple[int, int]:
        """Returns ``(speaker_target_count, table_target_count)`` on ``space``."""
        managed = self._spaces.get(str(space))
        if managed is None:
            raise KeyError(f"unknown belief space {space!r}")
        return managed.claim_ledger.counts(speaker_id, target_id, polarity)

    def raw_likelihood_components(
        self,
        op: ActionLikelihoodOp,
        *,
        space_id: str = "focal",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Public accessor for unscaled ``(L0, L1, L2)`` likelihood arrays on ``space_id``."""
        target = self.get_space(space_id)
        return raw_likelihood_components(
            op,
            target,
            public_space=self.public_space,
            likelihood_floor=self.likelihood_floor,
        )

    # -- Core telemetry & Bayesian modulation ---------------------------
    @staticmethod
    def _should_skip_update(op: ActionLikelihoodOp) -> bool:
        """Forced singleton moves carry zero voluntary choice signal."""
        return len(op.legal_actions) == 1 and not op.force_likelihood_update

    def _capacity_entropy(self, space: ConstraintSpace) -> float:
        """Prior-capacity-normalized entropy in ``[0.0, 1.0]``."""
        if space.support_size() <= 1:
            return 0.0
        raw = space.entropy(normalized=False) / self._initial_log_capacity
        return clamp(raw, 0.0, 1.0)

    def _modulation_payload(
        self,
        op: ActionLikelihoodOp,
        managed: ManagedBeliefSpace,
        *,
        include_recent_breaches: bool = True,
    ) -> dict[str, Any]:
        space = managed.space
        ledger = managed.ledger
        actor = str(op.actor_id)
        act = str(op.action)
        actor_count = int(ledger.actor_counts.get(actor, {}).get(act, 0))
        actor_total = int(ledger.actor_totals.get(actor, 0))
        table_count = int(ledger.table_counts.get(act, 0))
        table_total = int(ledger.table_total)
        spread, tv_uniform = intrinsic_diagnosticity(op, space)
        choice_count = len(op.legal_actions)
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
            op.strategic_label_likelihoods or op.public_label_likelihoods
        )
        cond_lookup = conditioned_lookup(
            op, space, likelihood_floor=self.likelihood_floor
        )
        if cond_lookup is not None:
            matrix, clamped_counts, actor_label_ids, _k_max = cond_lookup
            world_lik = np.maximum(
                self.likelihood_floor, matrix[clamped_counts, actor_label_ids]
            )
            probs = world_probabilities(space)
            label_likelihoods: dict[str, float] = {}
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
                        max(
                            0.0,
                            0.5 * sum(abs((v / total_vals) - uniform_p) for v in cond_vals),
                        ),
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
        prior_mass = sum(
            max(0.0, float(actor_prior.get(label, 0.0))) for label in labels
        )
        peak_action_likelihood = max(
            (
                float(label_likelihoods.get(label, self.likelihood_floor))
                for label in labels
            ),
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
            "observer_id": managed.observer_id,
            "space_kind": managed.space_kind,
            "is_self_actor": bool(
                managed.allow_self_actor and actor == managed.observer_id
            ),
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
            "domain_context": dict(op.domain_context),
        }

    def _modulate(
        self,
        op: ActionLikelihoodOp,
        managed: ManagedBeliefSpace,
        *,
        is_preview: bool = False,
        payload: Mapping[str, Any] | None = None,
    ) -> _Modulation:
        """Calls the belief-modulator slot and clamps to Core-safe finite bounds."""
        if not is_preview:
            self._features_calls += 1
        effective_payload = (
            dict(payload)
            if payload is not None
            else self._modulation_payload(
                op,
                managed,
                include_recent_breaches=not is_preview,
            )
        )
        belief_slot = DEFAULT_COGNITIVE_SCHEMA.slot_name_for_role(
            SlotRole.BELIEF_MODULATOR
        )
        raw = self.slot_runner.call(
            belief_slot,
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

        sharpness = _bounded(mapping.get("evidence_sharpness", 1.0), 1.0, 0.0, 4.0)
        strategic_bias = _bounded(mapping.get("strategic_bias", 1.0), 1.0, 0.25, 4.0)
        noise_blend = _bounded(mapping.get("noise_blend", 0.0), 0.0, 0.0, 0.95)
        mixture_decay = _bounded(mapping.get("mixture_decay", 0.0), 0.0, 0.0, 0.50)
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

    def _update_actor_state(
        self,
        op: ActionLikelihoodOp,
        managed: ManagedBeliefSpace,
        *,
        prior_space: ConstraintSpace,
        prior_public_space: ConstraintSpace,
        mixture_decay: float = 0.0,
    ) -> ActorBeliefState:
        """Updates online actor mixture weights using strictly normalized Bayesian evidences."""
        state = self._ensure_actor_in(managed.states, op.actor_id)
        uniform, public, strategic = raw_likelihood_components(
            op,
            prior_space,
            public_space=prior_public_space,
            likelihood_floor=self.likelihood_floor,
        )
        probabilities = world_probabilities(prior_space)
        new_weights = update_actor_mixture_weights(
            probabilities,
            uniform,
            public,
            strategic,
            mixture_weights=state.mixture_weights,
            prior_weights=self._normalized_prior,
            mixture_decay=mixture_decay,
        )
        successes = state.approval_successes
        failures = state.approval_failures
        if op.approval is not None:
            if op.approval:
                successes += 1
            else:
                failures += 1
        prior_a, prior_b = self.approval_prior
        alpha = (prior_a + successes) / (prior_a + prior_b + successes + failures)
        new_state = ActorBeliefState(
            mixture_weights=new_weights,
            alpha=float(alpha),
            approval_successes=successes,
            approval_failures=failures,
        )
        managed.states[op.actor_id] = new_state
        return new_state

    # -- Hypothetical previews (visibility-gated) -----------------------
    def preview_public(self, op: ActionLikelihoodOp) -> ConstraintSpace:
        """Returns the public space after a hypothetical public observation."""
        if op.scope != "public":
            raise ValueError("preview_public requires a public observation")
        return self.preview_space("public", op)

    def public_shift(self, op: ActionLikelihoodOp) -> float:
        """Total-variation public belief shift caused by a public action."""
        if op.scope != "public":
            return 0.0
        return self.space_shift("public", op)

    def self_exposure_shift(self, op: ActionLikelihoodOp) -> float:
        """Public anomaly shift plus non-negative self-role disclosure toward focal belief."""
        if op.scope != "public":
            return 0.0
        return self.space_exposure_shift("public", op)

    def preview_space(self, space_id: str, op: ActionLikelihoodOp) -> ConstraintSpace:
        """Returns a copy of ``space_id`` after a hypothetical observation.

        Visibility-gated: if ``space_id`` does not receive ``op.scope`` /
        ``op.group_members``, returns an unmodified copy of the space.
        """
        key = str(space_id)
        managed = self._spaces.get(key)
        if managed is None or not managed.allow_preview:
            raise KeyError(f"unknown previewable belief space {space_id!r}")
        candidate = managed.space.copy()
        if not managed.receives(op.scope, op.group_members) or self._should_skip_update(
            op
        ):
            return candidate
        state = self._ensure_actor_in(dict(managed.states), op.actor_id)
        preview_managed = ManagedBeliefSpace(
            space_id=managed.space_id,
            space_kind=managed.space_kind,
            observer_id=managed.observer_id,
            space=candidate,
            states=dict(managed.states),
            ledger=managed.ledger,
            claim_ledger=managed.claim_ledger,
            spec=managed.spec,
        )
        modulation = self._modulate(op, preview_managed, is_preview=True)
        likelihoods = tempered_space_likelihoods(
            op,
            candidate,
            public_space=self.public_space,
            mixture_weights=state.mixture_weights,
            prior_weights=self._normalized_prior,
            evidence_sharpness=modulation.evidence_sharpness,
            strategic_bias=modulation.strategic_bias,
            noise_blend=modulation.noise_blend,
            mixture_decay=modulation.mixture_decay,
            label_multipliers=modulation.label_multipliers,
            likelihood_floor=self.likelihood_floor,
        )
        candidate.apply_world_likelihoods(
            likelihoods, likelihood_floor=self.likelihood_floor
        )
        return candidate

    def space_shift(self, space_id: str, op: ActionLikelihoodOp) -> float:
        """Total-variation belief shift on ``space_id`` caused by ``op``."""
        key = str(space_id)
        managed = self._spaces.get(key)
        if managed is None or not managed.allow_preview:
            raise KeyError(f"unknown previewable belief space {space_id!r}")
        if not managed.receives(op.scope, op.group_members):
            return 0.0
        before = managed.space.marginals()
        preview = self.preview_space(key, op)
        return belief_shift(before, preview.marginals())

    def space_exposure_shift(self, space_id: str, op: ActionLikelihoodOp) -> float:
        """Anomaly shift on ``space_id`` plus self-role disclosure toward focal belief."""
        key = str(space_id)
        managed = self._spaces.get(key)
        if managed is None or not managed.allow_preview:
            raise KeyError(f"unknown previewable belief space {space_id!r}")
        if not managed.receives(op.scope, op.group_members):
            return 0.0
        before = managed.space.marginals()
        preview = self.preview_space(key, op)
        after = preview.marginals()
        table_shift = belief_shift(before, after)
        actor = op.actor_id
        focal_actor = self.focal_space.marginals().get(actor)
        before_actor = before.get(actor)
        after_actor = after.get(actor)
        if not focal_actor or not before_actor or not after_actor:
            return table_shift
        target_labels = (
            set(op.exposure_labels)
            if op.exposure_labels is not None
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

    # -- Breach & commitment tracking -----------------------------------
    def breach_rates(self) -> dict[str, float]:
        """Per-actor breach rate over observed actions in ``[0, 1]``."""
        focal_ledger = self._spaces["focal"].ledger
        actors = set(focal_ledger.actor_totals) | set(focal_ledger.actor_breaches)
        return {
            actor: clamp(
                float(focal_ledger.actor_breaches.get(actor, 0))
                / float(max(1, focal_ledger.actor_totals.get(actor, 0))),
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
        for managed in self._spaces.values():
            managed.ledger.record_breach(actor)

    # -- Unified op dispatch --------------------------------------------
    def apply_op(
        self,
        op: BeliefUpdateOp,
        *,
        event_scope: str,
        event_group: tuple[str, ...] = (),
        recent_breach_actors: frozenset[str] = frozenset(),
    ) -> bool:
        """Dispatches a typed ``BeliefUpdateOp`` into the matching belief update."""
        prev_recent = set(self._recent_breach_actors)
        if recent_breach_actors:
            self._recent_breach_actors = prev_recent | {
                str(actor) for actor in recent_breach_actors
            }
        norm_scope = _normalize_scope(event_scope)
        try:
            if isinstance(op, ActionLikelihoodOp):
                clamped = op.clamped_to_envelope(norm_scope, event_group)
                self.observe(clamped)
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
                        scope=norm_scope,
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
                        scope=norm_scope,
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
                        scope=norm_scope,
                        group_members=event_group,
                        preserve_eliminated=bool(op.preserve_eliminated),
                    )
                )
            if isinstance(op, RelationalClaimOp):
                return bool(
                    self.apply_relational_claim(
                        op,
                        event_scope=norm_scope,
                        event_group=event_group,
                    )
                )
            if isinstance(op, CommitmentObservedOp):
                count = len(op.commitments) or (1 if op.summary.strip() else 0)
                if count <= 0:
                    return False
                recorded = False
                for managed in self._spaces.values():
                    if managed.receives(norm_scope, event_group):
                        managed.ledger.record_commitment(op.actor_id, count)
                        recorded = True
                return recorded
            return False
        finally:
            self._recent_breach_actors = prev_recent

    def observe(self, op: ActionLikelihoodOp) -> ActorBeliefState:
        """Updates all visible spaces from ``op`` using one pre-step public anchor."""
        if self._should_skip_update(op):
            return self._ensure_actor(op.actor_id)
        try:
            # Snapshot pre-step public_space ONCE so focal, public, and group
            # spaces all compute L1 public-consensus against the exact same
            # pre-update public distribution.
            prior_public_space = self.public_space.copy()
            prior_public_marginals = prior_public_space.marginals().get(op.actor_id, {})

            # Order focal first so OPE capture step and returned focal ActorBeliefState
            # are deterministic regardless of dict insertion order.
            ordered_spaces: list[ManagedBeliefSpace] = [
                self._spaces["focal"],
                self._spaces["public"],
                *(
                    managed
                    for managed in self._spaces.values()
                    if managed.space_kind == "group"
                ),
            ]
            focal_new_state: ActorBeliefState | None = None
            for managed in ordered_spaces:
                if not managed.receives(op.scope, op.group_members):
                    continue
                state = self._ensure_actor_in(managed.states, op.actor_id)
                payload = self._modulation_payload(op, managed)
                mod = self._modulate(op, managed, payload=payload)
                if (
                    managed.capture_ope_records
                    and len(self._modulation_records) < self._max_captured_modulations
                ):
                    pub_prior_vec = {
                        str(lbl): float(prior_public_marginals.get(lbl, 0.0))
                        for lbl in payload.get("labels", ())
                    }
                    label_world_counts: dict[str, int] = {}
                    if op.actor_id in managed.space.entities:
                        actor_col = managed.space.entities.index(op.actor_id)
                        finite_mask = np.isfinite(managed.space.log_weights)
                        if not bool(finite_mask.any()):
                            finite_mask = np.ones(
                                managed.space.log_weights.shape, dtype=bool
                            )
                        counts_by_idx = np.bincount(
                            managed.space.label_matrix[finite_mask, actor_col],
                            minlength=len(managed.space.labels),
                        )
                        for idx, lbl_name in enumerate(managed.space.labels):
                            label_world_counts[str(lbl_name)] = int(counts_by_idx[idx])
                    self._modulation_records.append(
                        {
                            "actor_id": str(op.actor_id),
                            "payload": dict(payload),
                            "labels": list(payload.get("labels", ())),
                            "label_likelihoods": dict(
                                payload.get("label_likelihoods", {})
                            ),
                            "public_label_likelihoods": (
                                dict(op.public_label_likelihoods)
                                if op.public_label_likelihoods is not None
                                else None
                            ),
                            "legal_action_count": len(op.legal_actions),
                            "step": int(self._features_calls),
                            "prior_before": dict(payload.get("actor_prior", {})),
                            "public_prior_before": pub_prior_vec,
                            "label_world_counts": label_world_counts,
                            "mixture_weights_before": list(state.mixture_weights),
                            "prior_weights": list(self._normalized_prior),
                            "likelihood_floor": float(self.likelihood_floor),
                        }
                    )
                prior_space = managed.space.copy()
                likelihoods = tempered_space_likelihoods(
                    op,
                    managed.space,
                    public_space=prior_public_space,
                    mixture_weights=state.mixture_weights,
                    prior_weights=self._normalized_prior,
                    evidence_sharpness=mod.evidence_sharpness,
                    strategic_bias=mod.strategic_bias,
                    noise_blend=mod.noise_blend,
                    mixture_decay=mod.mixture_decay,
                    label_multipliers=mod.label_multipliers,
                    likelihood_floor=self.likelihood_floor,
                )
                updated_state = self._update_actor_state(
                    op,
                    managed,
                    prior_space=prior_space,
                    prior_public_space=prior_public_space,
                    mixture_decay=mod.mixture_decay,
                )
                managed.space.apply_world_likelihoods(
                    likelihoods, likelihood_floor=self.likelihood_floor
                )
                managed.ledger.record(op.actor_id, op.action)
                if managed.space_kind == "focal":
                    focal_new_state = updated_state
            return focal_new_state or self._ensure_actor(op.actor_id)
        finally:
            self._recent_breach_actors.clear()

    def apply_constraint(
        self,
        constraint: SubsetCountConstraint,
        *,
        scope: str = "public",
        group_members: Collection[str] = (),
        prune_dead_worlds: bool = True,
    ) -> bool:
        """Applies a hard ``SubsetCountConstraint`` across all spaces matching ``scope``."""
        applied = False
        clean_scope = _normalize_scope(scope)
        for managed in self._spaces.values():
            if not managed.receives(clean_scope, group_members):
                continue
            if managed.space.conflict_detected:
                continue
            try:
                if managed.space.add_constraint(constraint):
                    applied = True
                    managed.claim_ledger.decay_table_counts()
                    if prune_dead_worlds:
                        managed.space = prune_space_if_needed(managed.space)
            except (KeyError, ValueError):
                continue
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
        clean_scope = _normalize_scope(scope)
        applied = False
        for managed in self._spaces.values():
            if not managed.receives(clean_scope, group_members):
                continue
            if _apply_subset_to_space(
                managed.space,
                clean_entities,
                clean_labels,
                observed_count=observed_count,
                event_rate=event_rate,
                likelihood_floor=self.likelihood_floor,
            ):
                managed.claim_ledger.decay_table_counts()
                applied = True
        return applied

    # -- Relational claim updates & zero-LLM speech appraisal -----------
    def _relational_claim_likelihoods(
        self,
        op: RelationalClaimOp,
        space: ConstraintSpace,
        *,
        p_pub_match: float,
        is_preview: bool = False,
    ) -> np.ndarray | None:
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
        world_lik: np.ndarray = np.maximum(
            floor, lik_table[speaker_label_ids, target_match]
        )
        return world_lik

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
        """Applies a text-grounded ``RelationalClaimOp`` with echo and breach discounting."""
        if not is_preview and not self.enable_claim_updates:
            return False
        if not op.target_labels or op.speaker_id == op.target_id:
            return False
        norm_event_scope = _normalize_scope(event_scope)
        clamped_op = op.clamped_to_envelope(norm_event_scope, tuple(event_group))
        effective_scope: ObservationScope = clamped_op.scope
        effective_group: tuple[str, ...] = clamped_op.group_members

        # Snapshot pre-step public_space once for consistent uninformed anchors.
        prior_public = self.public_space.copy()
        try:
            if op.target_id in prior_public.entities and any(
                lbl in prior_public.labels for lbl in op.target_labels
            ):
                p_pub_match = float(
                    prior_public.prob_subset_count(
                        (op.target_id,), op.target_labels, min_count=1
                    )
                )
            else:
                p_pub_match = 0.5
        except (KeyError, ValueError):
            p_pub_match = 0.5
        p_pub_match = clamp(p_pub_match, 0.0, 1.0)

        applied = False
        floor = self.likelihood_floor
        g_self = clamp(float(gamma_self), 0.0, 1.0)
        g_echo = clamp(float(gamma_echo), 0.0, 1.0)
        for managed in self._spaces.values():
            if not managed.receives(effective_scope, effective_group):
                continue
            if managed.space.conflict_detected:
                continue
            raw_lik = self._relational_claim_likelihoods(
                op, managed.space, p_pub_match=p_pub_match, is_preview=is_preview
            )
            if raw_lik is None:
                continue
            k_self, k_echo = managed.claim_ledger.counts(
                op.speaker_id, op.target_id, op.polarity
            )
            total_actions = max(
                1, int(managed.ledger.actor_totals.get(op.speaker_id, 0))
            )
            breach_rate = clamp(
                float(managed.ledger.actor_breaches.get(op.speaker_id, 0))
                / float(total_actions),
                0.0,
                1.0,
            )
            novelty = 1.0 if is_preview else clamp(1.0 - p_pub_match, 0.10, 1.0)
            weight = (g_self**k_self) * (g_echo**k_echo) * (1.0 - breach_rate) * novelty
            managed.claim_ledger.record(op.speaker_id, op.target_id, op.polarity)
            if weight <= 1e-9:
                applied = True
                continue
            effective_lik = np.maximum(floor, np.exp(weight * np.log(raw_lik)))
            try:
                managed.space.apply_world_likelihoods(
                    effective_lik, likelihood_floor=floor
                )
                applied = True
            except (KeyError, ValueError):
                continue
        return applied

    def preview_utterance(
        self,
        claims: Sequence[RelationalClaimOp],
        *,
        fragile_labels: Sequence[str] = (),
        audience_space: str = "public",
    ) -> UtterancePreview:
        """Zero-LLM hypothetical preview of emitting ``claims`` on a forked tracker."""
        return _preview_utterance(
            self,
            claims,
            fragile_labels=fragile_labels,
            audience_space=audience_space,
        )

    def appraise_speech_ops(
        self,
        ops: Sequence[BeliefUpdateOp],
        *,
        audience_space: str = "public",
        fragile_labels: Sequence[str] = (),
    ) -> SpeechEpistemicAppraisal:
        """Zero-LLM hypothetical appraisal of candidate speech ops on a forked tracker."""
        return _appraise_speech_ops(
            self,
            ops,
            audience_space=audience_space,
            fragile_labels=fragile_labels,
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
        clean_scope = _normalize_scope(scope)
        base_stationary = frozenset(
            str(item) for item in stationary_entities if str(item)
        )
        focal_stationary = (
            base_stationary
            if focal_stationary_entities is None
            else (
                base_stationary
                | frozenset(
                    str(item) for item in focal_stationary_entities if str(item)
                )
            )
        )
        applied = False
        for managed in self._spaces.values():
            if not managed.receives(clean_scope, group_members):
                continue
            stationary = (
                focal_stationary if managed.include_focal_stationary else base_stationary
            )
            if _apply_markov_to_space(
                managed.space,
                transition_matrix=transition_matrix,
                drift_rate=drift_rate,
                entity_transitions=entity_transitions,
                stationary_entities=stationary,
                preserve_eliminated=preserve_eliminated,
            ):
                applied = True
        return applied

    # -- Calibration write-back & summaries -----------------------------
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

    def entropies(self) -> dict[str, float]:
        return {
            space_id: float(self._capacity_entropy(managed.space))
            for space_id, managed in self._spaces.items()
        }

    def posterior(self, space: str = "focal") -> dict[str, dict[str, float]]:
        return self.get_space(space).marginals()


__all__ = [
    "ActorBeliefState",
    "GroupSpaceKind",
    "GroupSpaceMode",
    "GroupSpaceRole",
    "GroupSpaceSpec",
    "HeterogeneousBeliefTracker",
    "ManagedBeliefSpace",
    "SpeechEpistemicAppraisal",
    "TrackerBeliefView",
    "TrackerSnapshot",
    "UtterancePreview",
    "VALID_GROUP_SPACE_MODES",
    "belief_shift",
    "normalize_group_space_mode",
]
