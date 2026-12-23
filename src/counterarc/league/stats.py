"""Paired statistical tests for league evaluation."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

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


@dataclass(frozen=True)
class PairedComparisonReport:
    """Paired deal-level statistical comparison between candidate A and B."""

    deals: int
    mean_utility_delta: float
    ci_low: float
    ci_high: float
    sign_flip_p: float
    mcnemar_p: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "deals": int(self.deals),
            "mean_utility_delta": float(self.mean_utility_delta),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "sign_flip_p": float(self.sign_flip_p),
            "mcnemar_p": float(self.mcnemar_p),
        }


def compare_deal_outcomes(
    utilities_a: Sequence[float],
    utilities_b: Sequence[float],
    wins_a: Sequence[float] = (),
    wins_b: Sequence[float] = (),
    *,
    confidence: float = 0.95,
    resamples: int = 2_000,
    seed: int = 0,
) -> PairedComparisonReport:
    """Compares two genomes evaluated on identical paired duplicate deals."""
    if len(utilities_a) != len(utilities_b):
        raise ValueError("paired utility sequences must have the same length")
    deltas = [
        float(left) - float(right)
        for left, right in zip(utilities_a, utilities_b, strict=True)
    ]
    mean_delta, ci_low, ci_high = paired_bootstrap_ci(
        deltas, confidence=confidence, resamples=resamples, seed=seed
    )
    sf_p = paired_sign_flip_p(deltas, seed=seed)
    if wins_a and wins_b and len(wins_a) == len(wins_b):
        mc_p = mcnemar_paired_p(wins_a, wins_b)
    else:
        mc_p = mcnemar_paired_p(
            [1.0 if d > 0 else 0.0 for d in deltas],
            [1.0 if d < 0 else 0.0 for d in deltas],
        )
    return PairedComparisonReport(
        deals=len(deltas),
        mean_utility_delta=mean_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        sign_flip_p=sf_p,
        mcnemar_p=mc_p,
    )


__all__ = [
    "PairedComparisonReport",
    "compare_deal_outcomes",
    "mcnemar_paired_p",
    "paired_bootstrap_ci",
    "paired_sign_flip_p",
]
