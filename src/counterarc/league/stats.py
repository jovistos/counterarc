"""Paired statistical tests for league evaluation."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest


def two_sided_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant cell counts."""
    if int(b) < 0 or int(c) < 0:
        raise ValueError("discordant counts must be non-negative")
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    result = binomtest(min(int(b), int(c)), n, 0.5, alternative="two-sided")
    return float(min(1.0, max(0.0, float(result.pvalue))))


def mcnemar_paired_p(wins_a: Sequence[float], wins_b: Sequence[float]) -> float:
    """Compares paired outcomes in two conditions with McNemar's exact test."""
    if len(wins_a) != len(wins_b):
        raise ValueError("paired outcome sequences must have the same length")
    b = sum(1 for left, right in zip(wins_a, wins_b, strict=True) if left > right)
    c = sum(1 for left, right in zip(wins_a, wins_b, strict=True) if right > left)
    return two_sided_mcnemar_p(b, c)


def paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 2_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Returns ``(mean_delta, ci_low, ci_high)`` by paired bootstrap over deals."""
    values = np.asarray([float(delta) for delta in deltas], dtype=float)
    if values.size == 0:
        return (0.0, 0.0, 0.0)
    mean_delta = float(values.mean())
    clean_confidence = max(0.0, min(1.0, float(confidence)))
    if values.size == 1 or resamples <= 0:
        return (mean_delta, mean_delta, mean_delta)
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, values.size, size=(int(resamples), values.size))
    bootstrap_means = values[indices].mean(axis=1)
    alpha = (1.0 - clean_confidence) / 2.0
    low = float(np.quantile(bootstrap_means, alpha))
    high = float(np.quantile(bootstrap_means, 1.0 - alpha))
    return (mean_delta, low, high)


def paired_sign_flip_p(
    deltas: Sequence[float],
    *,
    max_exact_n: int = 16,
    permutations: int = 4_000,
    seed: int = 0,
) -> float:
    """Exact randomization (N<=16) or Monte-Carlo sign-flip paired test."""
    values = np.asarray([float(delta) for delta in deltas], dtype=float)
    if values.size == 0:
        return 1.0
    observed = abs(float(values.sum()))
    if observed <= 1e-15:
        return 1.0
    if values.size <= int(max_exact_n):
        total = 0
        extreme = 0
        for sign_tuple in itertools.product((1.0, -1.0), repeat=int(values.size)):
            total += 1
            statistic = abs(float(np.dot(values, np.asarray(sign_tuple))))
            if statistic >= observed - 1e-12:
                extreme += 1
        return float(extreme / total) if total else 1.0
    count = max(1, int(permutations))
    rng = np.random.default_rng(int(seed))
    sign_matrix = rng.choice(
        np.asarray([-1.0, 1.0]), size=(count, int(values.size))
    )
    statistics = np.abs(sign_matrix @ values)
    extreme = int(np.count_nonzero(statistics >= observed - 1e-12))
    return float((extreme + 1) / (count + 1))


__all__ = [
    "mcnemar_paired_p",
    "paired_bootstrap_ci",
    "paired_sign_flip_p",
    "two_sided_mcnemar_p",
]
