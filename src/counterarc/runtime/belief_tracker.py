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
from typing import Any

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

from counterarc.core.sandbox import SandboxedSlotRunner


@dataclass(frozen=True)
class ActionObservation:
    """A public or private action with optional per-label behavioral models."""

    actor_id: str
    action: str
    legal_actions: tuple[str, ...] = ()
    public_label_likelihoods: Mapping[str, float] | None = None
    strategic_label_likelihoods: Mapping[str, float] | None = None
    approval: bool | None = None
    exposure_labels: tuple[str, ...] | None = None
    context: Mapping[str, Any] = field(default_factory=dict)
    public: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "legal_actions", tuple(str(a) for a in self.legal_actions))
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
        object.__setattr__(self, "context", dict(self.context))


@dataclass(frozen=True)
class ActorBeliefState:
    """Online per-actor behavioral mixture and approval propensity."""

    mixture_weights: tuple[float, float, float]
    alpha: float
    approval_successes: int = 0
    approval_failures: int = 0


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


class HeterogeneousBeliefTracker:
    """Exact dual-space tracker with L0/L1/L2 behavioral marginalization."""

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
        self.focal_id = str(focal_id)
        self.slot_runner = slot_runner
        self.likelihood_floor = float(likelihood_floor)
        self.approval_prior = (float(approval_prior[0]), float(approval_prior[1]))
        self._mixture_prior = tuple(float(value) for value in mixture_prior)
        normalized_prior = tuple(
            value / sum(self._mixture_prior) for value in self._mixture_prior
        )
        self._seen_actions: dict[str, list[str]] = {}
        candidate_actors = (
            tuple(str(actor) for actor in actor_ids)
            if actor_ids is not None
            else tuple(public_space.entities)
        )
        self._states: dict[str, ActorBeliefState] = {
            actor: self._initial_state(normalized_prior) for actor in candidate_actors
        }
        self._features_calls = 0

    def _initial_state(self, weights: Sequence[float]) -> ActorBeliefState:
        prior_a, prior_b = self.approval_prior
        return ActorBeliefState(
            mixture_weights=(float(weights[0]), float(weights[1]), float(weights[2])),
            alpha=prior_a / (prior_a + prior_b),
        )

    def _ensure_actor(self, actor_id: str) -> ActorBeliefState:
        actor = str(actor_id)
        state = self._states.get(actor)
        if state is None:
            total = sum(self._mixture_prior)
            state = self._initial_state([value / total for value in self._mixture_prior])
            self._states[actor] = state
        return state

    @property
    def actor_states(self) -> Mapping[str, ActorBeliefState]:
        return dict(self._states)

    def mixture_weights(self, actor_id: str) -> tuple[float, float, float]:
        return self._ensure_actor(actor_id).mixture_weights

    def approval_propensity(self, actor_id: str) -> float:
        return self._ensure_actor(actor_id).alpha

    # -- Feature extraction and mixture components ----------------------
    def _feature_payload(self, observation: ActionObservation) -> dict[str, Any]:
        context = dict(observation.context)
        seen = self._seen_actions.get(observation.actor_id)
        if "seen_actions" not in context:
            context["seen_actions"] = list(seen or ())
        return {
            "action": observation.action,
            "actor_id": observation.actor_id,
            "focal_id": self.focal_id,
            "legal_actions": list(observation.legal_actions),
            "context": context,
        }

    def _extract_features(self, observation: ActionObservation) -> dict[str, Any]:
        self._features_calls += 1
        raw = self.slot_runner.call(
            "belief_features.py",
            "extract_belief_features",
            self._feature_payload(observation),
        )
        return dict(raw) if isinstance(raw, Mapping) else {}

    def _component_likelihoods(
        self,
        observation: ActionObservation,
        space: ConstraintSpace,
        features: Mapping[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        actor_id = observation.actor_id
        if actor_id not in space.entities:
            raise ValueError(f"actor {actor_id!r} is not in the constraint space")
        actor_column = space.entities.index(actor_id)
        actor_labels = [
            space.labels[int(label_index)]
            for label_index in space.label_matrix[:, actor_column]
        ]
        legal_count = len(observation.legal_actions)
        uniform_probability = 1.0 / float(legal_count) if legal_count > 0 else 1.0
        uniform = np.full(len(actor_labels), uniform_probability, dtype=float)

        public_mapping = observation.public_label_likelihoods
        strategic_mapping = observation.strategic_label_likelihoods
        floor = self.likelihood_floor

        if public_mapping is not None:
            public = np.asarray(
                [max(floor, float(public_mapping.get(label, floor))) for label in actor_labels],
                dtype=float,
            )
        else:
            public = uniform.copy()

        if strategic_mapping is not None:
            strategic = np.asarray(
                [max(floor, float(strategic_mapping.get(label, floor))) for label in actor_labels],
                dtype=float,
            )
        else:
            strategic = public.copy()

        public_weight = max(0.0, float(features.get("public_weight", 1.0)))
        strategic_weight = max(0.0, float(features.get("strategic_weight", 1.0)))
        return uniform, public * public_weight, strategic * strategic_weight

    def _mixture(
        self,
        observation: ActionObservation,
        space: ConstraintSpace,
        features: Mapping[str, Any],
        state: ActorBeliefState,
    ) -> np.ndarray:
        uniform, public, strategic = self._component_likelihoods(
            observation, space, features
        )
        weights = state.mixture_weights
        return weights[0] * uniform + weights[1] * public + weights[2] * strategic

    def _update_actor_state(
        self,
        observation: ActionObservation,
        features: Mapping[str, Any],
    ) -> ActorBeliefState:
        return self._update_actor_state_from_space(observation, features, self.focal_space)

    def _update_actor_state_from_space(
        self,
        observation: ActionObservation,
        features: Mapping[str, Any],
        space: ConstraintSpace,
    ) -> ActorBeliefState:
        state = self._ensure_actor(observation.actor_id)
        uniform, public, strategic = self._component_likelihoods(
            observation, space, features
        )
        probabilities = _world_probabilities(space)
        evidences = np.asarray(
            [
                float(np.sum(probabilities * component))
                for component in (uniform, public, strategic)
            ],
            dtype=float,
        )
        old_weights = np.asarray(state.mixture_weights, dtype=float)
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
        self._states[observation.actor_id] = new_state
        return new_state

    # -- Public / private updates ---------------------------------------
    def preview_public(self, observation: ActionObservation) -> ConstraintSpace:
        """Returns the public space after a hypothetical public observation."""
        if not observation.public:
            raise ValueError("preview_public requires a public observation")
        state = self._ensure_actor(observation.actor_id)
        features = self._extract_features(observation)
        candidate = self.public_space.copy()
        likelihoods = self._mixture(observation, candidate, features, state)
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

    def observe(self, observation: ActionObservation) -> ActorBeliefState:
        """Updates both spaces for public events and only the focal space otherwise."""
        state = self._ensure_actor(observation.actor_id)
        features = self._extract_features(observation)
        prior_focal = self.focal_space.copy()
        focal_likelihoods = self._mixture(
            observation, self.focal_space, features, state
        )
        new_state = self._update_actor_state_from_space(
            observation, features, prior_focal
        )
        if observation.public:
            public_likelihoods = self._mixture(
                observation, self.public_space, features, state
            )
            self.public_space.apply_world_likelihoods(
                public_likelihoods, likelihood_floor=self.likelihood_floor
            )
        self.focal_space.apply_world_likelihoods(
            focal_likelihoods, likelihood_floor=self.likelihood_floor
        )
        seen = self._seen_actions.setdefault(observation.actor_id, [])
        if observation.action not in seen:
            seen.append(observation.action)
            if len(seen) > 64:
                del seen[: len(seen) - 64]
        return new_state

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
        target_space = self.focal_space if space == "focal" else self.public_space
        state = self._ensure_actor(observation.actor_id)
        features = self._extract_features(observation)
        likelihoods = self._mixture(observation, target_space, features, state)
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
        if self.focal_space.entropy(normalized=True) < float(entropy_threshold):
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
        return {
            "public": float(self.public_space.entropy(normalized=True)),
            "focal": float(self.focal_space.entropy(normalized=True)),
        }

    def posterior(self, space: str = "focal") -> dict[str, dict[str, float]]:
        target = self.focal_space if space == "focal" else self.public_space
        return target.marginals()


__all__ = [
    "ActionObservation",
    "ActorBeliefState",
    "HeterogeneousBeliefTracker",
    "belief_shift",
]
