"""Exact shared Bayesian mixture tempering kernels.

Shared 1:1 between ``HeterogeneousBeliefTracker`` (online inference) and
``OfflineTraceEvaluator`` (zero-LLM offline policy evaluation) so online and
offline belief updates can never drift.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def tempered_bayesian_mixture(
    uniform: np.ndarray,
    public: np.ndarray,
    strategic: np.ndarray,
    *,
    mixture_weights: tuple[float, float, float],
    prior_weights: tuple[float, float, float] = (0.15, 0.35, 0.50),
    evidence_sharpness: float = 1.0,
    strategic_bias: float = 1.0,
    noise_blend: float = 0.0,
    mixture_decay: float = 0.0,
    label_multipliers: Mapping[str, float] | None = None,
    state_labels: Sequence[str] | None = None,
    active_mask: np.ndarray | None = None,
    state_weights: Sequence[float] | np.ndarray | None = None,
    likelihood_floor: float = 1e-6,
) -> np.ndarray:
    """Computes the exact 3-component (L0/L1/L2) tempered likelihood vector.

    Preserves surviving prior support, normalizes ``label_multipliers`` over
    surviving states (weighted by ``state_weights`` when provided), applies
    ``mixture_decay`` and ``strategic_bias``, blends with uniform noise,
    tempers with ``evidence_sharpness``, and re-applies ``likelihood_floor``
    post-power so ``sharpness > 1.0`` matches
    ``ConstraintSpace.apply_world_likelihoods`` identically.
    """
    u = np.asarray(uniform, dtype=float)
    p = np.asarray(public, dtype=float)
    s = np.asarray(strategic, dtype=float).copy()
    floor = max(1e-12, float(likelihood_floor))

    if label_multipliers and state_labels is not None:
        multipliers = np.asarray(
            [float(label_multipliers.get(str(lbl), 1.0)) for lbl in state_labels],
            dtype=float,
        )
        if multipliers.size == s.size and multipliers.size > 0 and not bool(
            np.all(multipliers == multipliers[0])
        ):
            tilted = s * multipliers
            if active_mask is not None and bool(np.asarray(active_mask, dtype=bool).any()):
                mask = np.asarray(active_mask, dtype=bool)
            else:
                mask = np.ones(s.shape, dtype=bool)
            mean_strategic: float
            mean_tilted: float
            if state_weights is not None:
                weights_arr = np.maximum(0.0, np.asarray(state_weights, dtype=float))
                masked_w = (
                    weights_arr[mask]
                    if weights_arr.shape == s.shape
                    else np.array([], dtype=float)
                )
                w_sum = float(np.sum(masked_w))
                if w_sum > 0.0 and math.isfinite(w_sum):
                    mean_strategic = float(np.sum(s[mask] * masked_w) / w_sum)
                    mean_tilted = float(np.sum(tilted[mask] * masked_w) / w_sum)
                else:
                    mean_strategic = float(np.mean(s[mask]))
                    mean_tilted = float(np.mean(tilted[mask]))
            else:
                mean_strategic = float(np.mean(s[mask]))
                mean_tilted = float(np.mean(tilted[mask]))
            if mean_strategic > 0.0 and mean_tilted > 0.0 and math.isfinite(mean_tilted):
                s = np.maximum(floor, tilted * (mean_strategic / mean_tilted))

    decay = max(0.0, min(0.50, float(mixture_decay)))
    w0, w1, w2 = (float(mixture_weights[0]), float(mixture_weights[1]), float(mixture_weights[2]))
    if decay > 0.0:
        pr0, pr1, pr2 = (float(prior_weights[0]), float(prior_weights[1]), float(prior_weights[2]))
        pr_sum = pr0 + pr1 + pr2
        if pr_sum > 0.0:
            pr0, pr1, pr2 = pr0 / pr_sum, pr1 / pr_sum, pr2 / pr_sum
        w0 = (1.0 - decay) * w0 + decay * pr0
        w1 = (1.0 - decay) * w1 + decay * pr1
        w2 = (1.0 - decay) * w2 + decay * pr2

    bias = max(0.25, min(4.0, float(strategic_bias)))
    w2_tilted = w2 * bias
    w_total = w0 + w1 + w2_tilted
    if w_total > 0.0 and math.isfinite(w_total):
        n0, n1, n2 = w0 / w_total, w1 / w_total, w2_tilted / w_total
    else:
        n0, n1, n2 = w0, w1, w2

    nb = max(0.0, min(0.95, float(noise_blend)))
    raw_mix = n0 * u + n1 * p + n2 * s
    blended = (1.0 - nb) * raw_mix + nb * u
    safe: np.ndarray = np.maximum(blended, floor)

    sharpness = max(0.0, min(4.0, float(evidence_sharpness)))
    if abs(sharpness - 1.0) <= 1e-12:
        return safe
    tempered: np.ndarray = np.maximum(floor, np.power(safe, sharpness))
    return tempered


def update_actor_mixture_weights(
    prior_probs: np.ndarray,
    uniform: np.ndarray,
    public: np.ndarray,
    strategic: np.ndarray,
    *,
    mixture_weights: tuple[float, float, float],
    prior_weights: tuple[float, float, float] = (0.15, 0.35, 0.50),
    mixture_decay: float = 0.0,
) -> tuple[float, float, float]:
    """Updates L0/L1/L2 actor weights using strictly normalized Bayesian evidences."""
    probs = np.asarray(prior_probs, dtype=float)
    evidences = np.asarray(
        [
            float(np.sum(probs * np.asarray(component, dtype=float)))
            for component in (uniform, public, strategic)
        ],
        dtype=float,
    )
    decay = max(0.0, min(0.50, float(mixture_decay)))
    w0, w1, w2 = (float(mixture_weights[0]), float(mixture_weights[1]), float(mixture_weights[2]))
    if decay > 0.0:
        pr0, pr1, pr2 = (float(prior_weights[0]), float(prior_weights[1]), float(prior_weights[2]))
        pr_sum = pr0 + pr1 + pr2
        if pr_sum > 0.0:
            pr0, pr1, pr2 = pr0 / pr_sum, pr1 / pr_sum, pr2 / pr_sum
        old = np.asarray(
            [
                (1.0 - decay) * w0 + decay * pr0,
                (1.0 - decay) * w1 + decay * pr1,
                (1.0 - decay) * w2 + decay * pr2,
            ],
            dtype=float,
        )
    else:
        old = np.asarray([w0, w1, w2], dtype=float)
    updated = old * evidences
    total = float(updated.sum())
    if not math.isfinite(total) or total <= 0.0:
        norm = old
    else:
        norm = updated / total
    return (float(norm[0]), float(norm[1]), float(norm[2]))


def label_space_tempered_update(
    prior: np.ndarray,
    labels: Sequence[str],
    label_likelihoods: Mapping[str, float],
    *,
    legal_action_count: int = 2,
    mixture_weights: tuple[float, float, float] = (0.15, 0.35, 0.50),
    prior_weights: tuple[float, float, float] = (0.15, 0.35, 0.50),
    evidence_sharpness: float = 1.0,
    strategic_bias: float = 1.0,
    noise_blend: float = 0.0,
    mixture_decay: float = 0.0,
    label_multipliers: Mapping[str, float] | None = None,
    label_world_counts: Mapping[str, int | float] | None = None,
    public_prior: np.ndarray | None = None,
    public_label_likelihoods: Mapping[str, float] | None = None,
    likelihood_floor: float = 1e-6,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Exact 1-step label-space Bayesian replay matching ``HeterogeneousBeliefTracker``.

    Never resurrects eliminated ``0.0``-prior labels, weights ``label_multipliers``
    tilt normalization by surviving world multiplicity (``label_world_counts``)
    when provided, matches online ``L0 = 0.5`` when ``legal_action_count == 0``,
    synthesizes L1 consensus from ``public_prior`` (or ``prior`` when omitted),
    and updates actor mixture weights from pre-step marginal evidences.
    """
    prior_arr = np.asarray(prior, dtype=float)
    prior_sum = float(prior_arr.sum())
    if prior_sum > 0.0 and math.isfinite(prior_sum):
        prior_arr = prior_arr / prior_sum
    active_mask = prior_arr > 0.0
    floor = max(1e-12, float(likelihood_floor))

    k_actions = int(legal_action_count)
    uniform_p = 1.0 / float(k_actions) if k_actions > 0 else 0.5
    uniform = np.full(len(labels), uniform_p, dtype=float)
    strategic = np.asarray(
        [max(floor, float(label_likelihoods.get(str(lbl), floor))) for lbl in labels],
        dtype=float,
    )

    if public_label_likelihoods is not None and dict(public_label_likelihoods) != dict(
        label_likelihoods
    ):
        public = np.asarray(
            [
                max(floor, float(public_label_likelihoods.get(str(lbl), floor)))
                for lbl in labels
            ],
            dtype=float,
        )
    else:
        pub_p = prior_arr if public_prior is None else np.asarray(public_prior, dtype=float)
        pub_sum = float(pub_p.sum())
        if pub_sum > 0.0 and math.isfinite(pub_sum):
            pub_p = pub_p / pub_sum
            mean_lik = float(np.sum(pub_p * strategic))
        else:
            mean_lik = float(np.mean(strategic))
        public = 0.5 * mean_lik + 0.5 * strategic

    tilt_mask: np.ndarray = active_mask
    tilt_weights: np.ndarray | None = None
    if label_world_counts is not None:
        counts_arr = np.asarray(
            [
                max(0.0, float(label_world_counts.get(str(lbl), 0.0)))
                for lbl in labels
            ],
            dtype=float,
        )
        if counts_arr.shape == prior_arr.shape and bool((counts_arr > 0.0).any()):
            tilt_mask = counts_arr > 0.0
            tilt_weights = counts_arr

    likelihood = tempered_bayesian_mixture(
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
        state_labels=labels,
        active_mask=tilt_mask,
        state_weights=tilt_weights,
        likelihood_floor=floor,
    )
    new_weights = update_actor_mixture_weights(
        prior_arr,
        uniform,
        public,
        strategic,
        mixture_weights=mixture_weights,
        prior_weights=prior_weights,
        mixture_decay=mixture_decay,
    )
    unnorm = prior_arr * likelihood
    # Strictly preserve 0.0-prior eliminated labels.
    unnorm = np.where(active_mask, unnorm, 0.0)
    total = float(unnorm.sum())
    if total > 0.0 and math.isfinite(total):
        posterior = unnorm / total
    else:
        posterior = prior_arr.copy()
    return posterior, new_weights


__all__ = [
    "label_space_tempered_update",
    "tempered_bayesian_mixture",
    "update_actor_mixture_weights",
]
