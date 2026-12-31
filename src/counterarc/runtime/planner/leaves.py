"""Leaf-spec projection, credal bounds, survival discounting, and VoI math."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from canonarc.tom import ConstraintSpace

from counterarc.core.epistemic_ir import (
    CredalLeafSpec,
    FragileRoleSurvivalSpec,
    OutcomeBranchSpec,
    PointLeafSpec,
    SubsetThresholdLeafSpec,
)
from counterarc.core.sandbox import clamp, safe_float, saturate


def bounded_float(
    raw: Any,
    default: float,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    value = safe_float(raw, default)
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


def leaf_to_dict(
    leaf: PointLeafSpec,
    *,
    fail_probability: float | None = None,
    expected_info_gain: float = 0.0,
) -> dict[str, Any]:
    """Serializes a :class:`PointLeafSpec` into the leaf-evaluator payload dict."""
    features = {str(key): float(value) for key, value in leaf.domain_features.items()}
    if fail_probability is not None:
        features["fail_probability"] = float(fail_probability)
    return {
        "value": float(leaf.value),
        "confidence": float(leaf.confidence),
        "support": float(leaf.support),
        "risk": float(leaf.risk),
        "terminal": bool(leaf.terminal),
        "terminal_utility": (
            None if leaf.terminal_utility is None else float(leaf.terminal_utility)
        ),
        "expected_info_gain": bounded_float(expected_info_gain, 0.0, 0.0, 1.0),
        "support_weight": float(2.0 * saturate(leaf.support, 1.0)),
        "domain_features": features,
    }


def subset_threshold_bounds(
    spec: SubsetThresholdLeafSpec,
    focal_space: ConstraintSpace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Computes ``(expected, worst, best)`` leaf dicts from a subset-threshold belief spec."""
    entities = tuple(str(item) for item in spec.entities)
    target_labels = tuple(str(item) for item in spec.target_labels)
    required = max(1, int(spec.threshold_count))
    activation_rate = max(0.0, min(1.0, float(spec.activation_rate)))
    below_value = float(spec.below_threshold_value)
    above_value = float(spec.above_threshold_value)
    risk_scale = max(0.0, float(spec.risk_scale))

    def build_leaf(f_prob: float) -> dict[str, Any]:
        fail_prob = max(0.0, min(1.0, float(f_prob)))
        expected = (1.0 - fail_prob) * below_value + fail_prob * above_value
        confidence = 0.85 + 0.15 * abs(1.0 - 2.0 * fail_prob)
        badly_off = fail_prob if below_value >= above_value else (1.0 - fail_prob)
        point = PointLeafSpec(
            value=float(expected),
            confidence=float(confidence),
            support=float(spec.support),
            risk=float(risk_scale * badly_off),
            domain_features=dict(spec.domain_features),
        )
        return leaf_to_dict(point, fail_probability=fail_prob)

    known_entities = [entity for entity in entities if entity in focal_space.entities]
    known_labels = [label for label in target_labels if label in focal_space.labels]
    if not known_entities or not known_labels:
        clean = build_leaf(0.0)
        clean["confidence"] = 1.0
        return clean, dict(clean), dict(clean)

    fail_prob = 0.0
    supported: list[float] = []
    for count in range(0, len(known_entities) + 1):
        p_count = float(
            focal_space.prob_subset_count(
                known_entities, known_labels, min_count=count, max_count=count
            )
        )
        if p_count <= 1e-12:
            continue
        if count < required:
            conditional = 0.0
        else:
            survival = 0.0
            for failures in range(required):
                survival += (
                    math.comb(count, failures)
                    * (activation_rate**failures)
                    * ((1.0 - activation_rate) ** (count - failures))
                )
            conditional = max(0.0, min(1.0, 1.0 - survival))
        fail_prob += p_count * conditional
        supported.append(conditional)

    fail_prob = max(0.0, min(1.0, fail_prob))
    expected_leaf = build_leaf(fail_prob)
    if not supported:
        return expected_leaf, dict(expected_leaf), dict(expected_leaf)
    min_fail = min(supported)
    max_fail = max(supported)
    if below_value >= above_value:
        worst_leaf = build_leaf(max_fail)
        best_leaf = build_leaf(min_fail)
    else:
        worst_leaf = build_leaf(min_fail)
        best_leaf = build_leaf(max_fail)
    return expected_leaf, worst_leaf, best_leaf


def resolve_belief_leaf_bounds(
    branch: OutcomeBranchSpec,
    focal_space: ConstraintSpace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolves any :class:`OutcomeBranchSpec` leaf variant to ``(expected, worst, best)`` dicts."""
    leaf = branch.leaf
    if isinstance(leaf, PointLeafSpec):
        payload = leaf_to_dict(leaf)
        return payload, payload, payload
    if isinstance(leaf, CredalLeafSpec):
        return (
            leaf_to_dict(leaf.expected),
            leaf_to_dict(leaf.lower),
            leaf_to_dict(leaf.upper),
        )
    if isinstance(leaf, SubsetThresholdLeafSpec):
        return subset_threshold_bounds(leaf, focal_space)
    raise TypeError(f"unsupported leaf spec {type(leaf).__name__}")


def terminal_utility_bounds(
    branch: OutcomeBranchSpec,
    expected_leaf: Mapping[str, Any],
    worst_leaf: Mapping[str, Any],
    best_leaf: Mapping[str, Any],
) -> tuple[float, float, float]:
    """Resolves ``(expected, low, high)`` terminal utility without calling the leaf evaluator."""
    if branch.terminal_utility is not None:
        tu = bounded_float(branch.terminal_utility, 0.0, -10.0, 10.0)
        return tu, tu, tu
    raw_exp = expected_leaf.get("terminal_utility")
    raw_worst = worst_leaf.get("terminal_utility")
    raw_best = best_leaf.get("terminal_utility")
    if raw_exp is None and raw_worst is None and raw_best is None:
        return 0.0, 0.0, 0.0
    tu_exp = bounded_float(
        raw_exp if raw_exp is not None else 0.0, 0.0, -10.0, 10.0
    )
    tu_worst = bounded_float(
        raw_worst if raw_worst is not None else tu_exp, tu_exp, -10.0, 10.0
    )
    tu_best = bounded_float(
        raw_best if raw_best is not None else tu_exp, tu_exp, -10.0, 10.0
    )
    return (
        tu_exp,
        min(tu_exp, tu_worst, tu_best),
        max(tu_exp, tu_worst, tu_best),
    )


def apply_survival_discount(
    value: float,
    p_id: float,
    spec: FragileRoleSurvivalSpec,
) -> float:
    """Discounts positive surplus above ``baseline_utility`` by observer identification risk."""
    u0 = float(spec.baseline_utility)
    w = max(0.0, min(1.0, float(spec.weight)))
    surplus = float(value) - u0
    if surplus <= 0.0:
        return float(value)
    factor = max(0.0, 1.0 - w * max(0.0, min(1.0, float(p_id))))
    return u0 + factor * surplus


def binary_entropy(q: float) -> float:
    p = max(0.0, min(1.0, float(q)))
    if p <= 1e-15 or p >= 1.0 - 1e-15:
        return 0.0
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def subset_threshold_info_gain(
    spec: SubsetThresholdLeafSpec,
    focal_space: ConstraintSpace,
    log_capacity: float,
) -> float:
    """Exact normalized mutual information for a binary subset-threshold outcome."""
    known_entities = [
        str(item) for item in spec.entities if str(item) in focal_space.entities
    ]
    known_labels = [
        str(item) for item in spec.target_labels if str(item) in focal_space.labels
    ]
    if not known_entities or not known_labels:
        return 0.0
    required = max(1, int(spec.threshold_count))
    activation_rate = max(0.0, min(1.0, float(spec.activation_rate)))
    q_bar = 0.0
    cond_entropy = 0.0
    for count in range(0, len(known_entities) + 1):
        p_count = float(
            focal_space.prob_subset_count(
                known_entities, known_labels, min_count=count, max_count=count
            )
        )
        if p_count <= 1e-12:
            continue
        if count < required:
            q_c = 0.0
        else:
            survival = 0.0
            for failures in range(required):
                survival += (
                    math.comb(count, failures)
                    * (activation_rate**failures)
                    * ((1.0 - activation_rate) ** (count - failures))
                )
            q_c = max(0.0, min(1.0, 1.0 - survival))
        q_bar += p_count * q_c
        cond_entropy += p_count * binary_entropy(q_c)
    mi = binary_entropy(q_bar) - cond_entropy
    return clamp(mi / log_capacity, 0.0, 1.0)


def response_branch_kl_gains(
    world_probs: np.ndarray,
    likelihood_cols: Sequence[np.ndarray],
    log_capacity: float,
) -> tuple[float, tuple[float, ...]]:
    """Computes normalized response mutual information and per-branch KL gains.

    Returns ``(resp_mi, per_branch_kl_gains)``, each clamped to ``[0.0, 1.0]``.
    Before clamping, ``sum(p_bar[k] * kl_k) == I(W; R)`` and ``kl_k >= 0``.
    """
    n_branches = len(likelihood_cols)
    if n_branches < 2 or log_capacity <= 0.0:
        return 0.0, (0.0,) * n_branches
    w = np.asarray(world_probs, dtype=float)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return 0.0, (0.0,) * n_branches
    w = w / w_sum

    mat = np.stack(
        [np.maximum(1e-12, np.asarray(col, dtype=float)) for col in likelihood_cols],
        axis=1,
    )
    row_sums = mat.sum(axis=1, keepdims=True)
    p_resp = mat / np.maximum(row_sums, 1e-12)
    p_bar = w @ p_resp

    mask_bar = p_bar > 1e-15
    h_marg = float(-np.sum(p_bar[mask_bar] * np.log(p_bar[mask_bar])))
    safe_resp = np.where(p_resp > 1e-15, p_resp, 1.0)
    h_rows = -np.sum(
        np.where(p_resp > 1e-15, p_resp * np.log(safe_resp), 0.0),
        axis=1,
    )
    h_cond = float(np.sum(w * h_rows))
    resp_mi = clamp((h_marg - h_cond) / log_capacity, 0.0, 1.0)

    kl_gains: list[float] = []
    for col_idx in range(n_branches):
        pk = float(p_bar[col_idx])
        if pk <= 1e-15:
            kl_gains.append(0.0)
            continue
        col = p_resp[:, col_idx]
        post = (w * col) / pk
        mask = (post > 1e-15) & (col > 1e-15)
        if not np.any(mask):
            kl_gains.append(0.0)
            continue
        kl = float(np.sum(post[mask] * np.log(col[mask] / pk)))
        kl_gains.append(clamp(kl / log_capacity, 0.0, 1.0))

    return resp_mi, tuple(kl_gains)


__all__ = [
    "apply_survival_discount",
    "binary_entropy",
    "bounded_float",
    "leaf_to_dict",
    "resolve_belief_leaf_bounds",
    "response_branch_kl_gains",
    "subset_threshold_bounds",
    "subset_threshold_info_gain",
    "terminal_utility_bounds",
]
