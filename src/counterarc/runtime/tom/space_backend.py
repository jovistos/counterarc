"""Vectorized belief-space operations for ``runtime.tom``.

Delegates 3-component L0/L1/L2 mixture tempering directly to
:func:`counterarc.core.bayesian.tempered_bayesian_mixture` so online tracking
and zero-LLM offline OPE replay share the exact same math kernel.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence

import numpy as np
from canonarc.tom import ConstraintSpace

from counterarc.core.bayesian import tempered_bayesian_mixture
from counterarc.core.epistemic_ir import ActionLikelihoodOp


def world_probabilities(space: ConstraintSpace) -> np.ndarray:
    """Normalized probability distribution over surviving worlds in ``space``."""
    finite = np.isfinite(space.log_weights)
    if not bool(finite.any()):
        return np.zeros(space.log_weights.shape, dtype=float)
    max_log = float(np.max(space.log_weights[finite]))
    weights = np.where(finite, np.exp(space.log_weights - max_log), 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return np.zeros(space.log_weights.shape, dtype=float)
    return np.asarray(weights / total, dtype=float)


def entity_tv(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    """Total-variation distance between two label distributions for a single entity."""
    if not left or not right:
        return 0.0
    labels = set(left) | set(right)
    total_variation = 0.5 * sum(
        abs(float(left.get(label, 0.0)) - float(right.get(label, 0.0)))
        for label in labels
    )
    if total_variation <= 1e-12:
        return 0.0
    return min(1.0, max(0.0, total_variation))


def belief_shift(
    before: Mapping[str, Mapping[str, float]],
    after: Mapping[str, Mapping[str, float]],
) -> float:
    """Average total-variation distance between two marginal belief tables."""
    if not before or not after:
        return 0.0
    totals: list[float] = []
    for entity_id, before_labels in before.items():
        after_labels = after.get(entity_id)
        if after_labels is None:
            continue
        totals.append(entity_tv(before_labels, after_labels))
    return sum(totals) / len(totals) if totals else 0.0


def distributions_equal(
    left: ConstraintSpace, right: ConstraintSpace, *, tol: float = 1e-9
) -> bool:
    """Checks whether two ``ConstraintSpace`` objects assign identical world probabilities."""
    if tuple(left.entities) != tuple(right.entities) or tuple(left.labels) != tuple(right.labels):
        return False
    left_probs = world_probabilities(left)
    right_probs = world_probabilities(right)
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


def prune_space_if_needed(space: ConstraintSpace) -> ConstraintSpace:
    """Drops eliminated ``-inf`` worlds from ``space`` when valid worlds remain."""
    if space.conflict_detected:
        return space
    mask = np.isfinite(space.log_weights)
    if bool(mask.all()):
        return space
    try:
        return space.conditioned_on_mask(mask)
    except ValueError:
        return space


def conditioned_lookup(
    op: ActionLikelihoodOp,
    space: ConstraintSpace,
    *,
    likelihood_floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Builds ``(M, clamped_counts, actor_label_ids, k_max)`` for world-conditioned likelihoods."""
    table = op.conditioned_label_likelihoods
    if not table or not op.condition_entities or not op.condition_labels:
        return None
    actor_id = op.actor_id
    if actor_id not in space.entities:
        return None
    cond_cols = [
        space.entities.index(entity)
        for entity in op.condition_entities
        if entity in space.entities
    ]
    cond_label_ids = [
        space.labels.index(label)
        for label in op.condition_labels
        if label in space.labels
    ]
    if not cond_cols or not cond_label_ids:
        return None
    k_max = max(0, max(int(k) for k in table))
    floor = float(likelihood_floor)
    base_map = op.strategic_label_likelihoods or op.public_label_likelihoods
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


def public_conditioned_by_label(
    op: ActionLikelihoodOp,
    public_space: ConstraintSpace,
    matrix: np.ndarray,
    k_max: int,
    *,
    likelihood_floor: float,
) -> np.ndarray:
    """Marginalizes ``matrix`` strictly over ``public_space`` probabilities per actor label."""
    floor = float(likelihood_floor)
    n_labels = matrix.shape[1]
    pub_actor_id = op.actor_id
    pub_cond_cols = [
        public_space.entities.index(entity)
        for entity in op.condition_entities
        if entity in public_space.entities
    ]
    pub_cond_label_ids = [
        public_space.labels.index(label)
        for label in op.condition_labels
        if label in public_space.labels
    ]
    if (
        pub_actor_id not in public_space.entities
        or not pub_cond_cols
        or not pub_cond_label_ids
    ):
        fallback: np.ndarray = np.maximum(floor, matrix.mean(axis=0))
        return fallback
    pub_probs = world_probabilities(public_space)
    pub_counts = np.clip(
        np.isin(public_space.label_matrix[:, pub_cond_cols], pub_cond_label_ids).sum(
            axis=1
        ),
        0,
        k_max,
    )
    pub_actor_ids = public_space.label_matrix[
        :, public_space.entities.index(pub_actor_id)
    ]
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


def intrinsic_diagnosticity(
    op: ActionLikelihoodOp, space: ConstraintSpace
) -> tuple[float, float]:
    """Returns ``(likelihood_spread, tv_from_uniform)`` over active labels."""
    mapping = op.strategic_label_likelihoods or op.public_label_likelihoods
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


def raw_likelihood_components(
    op: ActionLikelihoodOp,
    space: ConstraintSpace,
    *,
    public_space: ConstraintSpace,
    likelihood_floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns proper unscaled ``(L0_uniform, L1_consensus, L2_strategic)`` arrays."""
    actor_id = op.actor_id
    if actor_id not in space.entities:
        raise ValueError(f"actor {actor_id!r} is not in the constraint space")
    actor_column = space.entities.index(actor_id)
    actor_labels = [
        space.labels[int(label_index)]
        for label_index in space.label_matrix[:, actor_column]
    ]
    legal_count = len(op.legal_actions)
    uniform_probability = 1.0 / float(legal_count) if legal_count > 0 else 0.5
    uniform = np.full(len(actor_labels), uniform_probability, dtype=float)

    public_mapping = op.public_label_likelihoods
    strategic_mapping = op.strategic_label_likelihoods
    floor = float(likelihood_floor)

    cond_lookup = conditioned_lookup(op, space, likelihood_floor=floor)
    if cond_lookup is not None:
        matrix, clamped_counts, actor_label_ids, k_max = cond_lookup
        strategic = np.maximum(floor, matrix[clamped_counts, actor_label_ids])
        pub_by_label = public_conditioned_by_label(
            op, public_space, matrix, k_max, likelihood_floor=floor
        )
        public = np.maximum(floor, pub_by_label[actor_label_ids])
        return uniform, public, strategic

    if strategic_mapping is not None:
        strategic = np.asarray(
            [
                max(floor, float(strategic_mapping.get(label, floor)))
                for label in actor_labels
            ],
            dtype=float,
        )
    elif public_mapping is not None:
        strategic = np.asarray(
            [
                max(floor, float(public_mapping.get(label, floor)))
                for label in actor_labels
            ],
            dtype=float,
        )
    else:
        strategic = uniform.copy()

    if (
        public_mapping is not None
        and strategic_mapping is not None
        and public_mapping != strategic_mapping
    ):
        public = np.asarray(
            [
                max(floor, float(public_mapping.get(label, floor)))
                for label in actor_labels
            ],
            dtype=float,
        )
    elif public_mapping is not None or strategic_mapping is not None:
        # Synthesize a genuinely distinct L1 public-consensus component strictly
        # from the pre-step ``public_space`` marginals so focal secrets never leak.
        pub_probs = world_probabilities(public_space)
        if public_space is space or (
            tuple(public_space.entities) == tuple(space.entities)
            and tuple(public_space.labels) == tuple(space.labels)
            and public_space.label_matrix.shape == space.label_matrix.shape
            and np.array_equal(public_space.label_matrix, space.label_matrix)
        ):
            pub_component = strategic
        else:
            pub_column = public_space.entities.index(actor_id)
            pub_labels = [
                public_space.labels[int(label_index)]
                for label_index in public_space.label_matrix[:, pub_column]
            ]
            source_map = (
                strategic_mapping
                if strategic_mapping is not None
                else public_mapping
            )
            assert source_map is not None
            pub_component = np.asarray(
                [
                    max(floor, float(source_map.get(label, floor)))
                    for label in pub_labels
                ],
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


def tempered_space_likelihoods(
    op: ActionLikelihoodOp,
    space: ConstraintSpace,
    *,
    public_space: ConstraintSpace,
    mixture_weights: tuple[float, float, float],
    prior_weights: tuple[float, float, float],
    evidence_sharpness: float,
    strategic_bias: float,
    noise_blend: float,
    mixture_decay: float,
    label_multipliers: Mapping[str, float] | None,
    likelihood_floor: float,
) -> np.ndarray:
    """Computes the exact tempered world-likelihood vector via ``core.bayesian``."""
    uniform, public, strategic = raw_likelihood_components(
        op, space, public_space=public_space, likelihood_floor=likelihood_floor
    )
    actor_labels: list[str] | None = None
    if label_multipliers:
        actor_column = space.entities.index(op.actor_id)
        actor_labels = [
            str(space.labels[int(label_index)])
            for label_index in space.label_matrix[:, actor_column]
        ]
    active_mask = np.isfinite(space.log_weights)
    return tempered_bayesian_mixture(
        uniform,
        public,
        strategic,
        mixture_weights=mixture_weights,
        prior_weights=prior_weights,
        evidence_sharpness=evidence_sharpness,
        strategic_bias=strategic_bias,
        noise_blend=noise_blend,
        mixture_decay=mixture_decay,
        label_multipliers=label_multipliers,
        state_labels=actor_labels,
        active_mask=active_mask,
        likelihood_floor=likelihood_floor,
    )


def apply_subset_likelihood(
    space: ConstraintSpace,
    entities: Sequence[str],
    target_labels: Sequence[str],
    *,
    observed_count: int,
    event_rate: float,
    likelihood_floor: float,
) -> bool:
    """Applies a binomial subset-count likelihood update to a single ``ConstraintSpace``."""
    if space.conflict_detected:
        return False
    known_cols = [
        space.entities.index(entity)
        for entity in entities
        if entity in space.entities
    ]
    known_label_indices = [
        space.labels.index(label)
        for label in target_labels
        if label in space.labels
    ]
    if not known_cols or not known_label_indices:
        return False
    observed = max(0, int(observed_count))
    rate = max(0.01, min(0.99, float(event_rate)))
    counts = np.isin(space.label_matrix[:, known_cols], known_label_indices).sum(axis=1)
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
        return False
    try:
        space.apply_world_likelihoods(
            likelihoods, likelihood_floor=float(likelihood_floor)
        )
    except (KeyError, ValueError):
        return False
    return True


def apply_markov_transition(
    space: ConstraintSpace,
    *,
    transition_matrix: (
        Sequence[Sequence[float]] | np.ndarray | Mapping[str, Mapping[str, float]] | None
    ) = None,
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
    preserve_eliminated: bool = True,
) -> bool:
    """Propagates one ``ConstraintSpace`` through a Markovian transition kernel."""
    if space.conflict_detected:
        return False
    return bool(
        space.apply_markov_transition(
            transition_matrix,
            drift_rate=drift_rate,
            entity_transitions=entity_transitions,
            stationary_entities=stationary_entities,
            preserve_eliminated=preserve_eliminated,
        )
    )


__all__ = [
    "apply_markov_transition",
    "apply_subset_likelihood",
    "belief_shift",
    "conditioned_lookup",
    "distributions_equal",
    "entity_tv",
    "intrinsic_diagnosticity",
    "prune_space_if_needed",
    "public_conditioned_by_label",
    "raw_likelihood_components",
    "tempered_space_likelihoods",
    "world_probabilities",
]
