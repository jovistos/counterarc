"""Paired statistical tests for league evaluation."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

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


def empirical_bernstein_radius(
    deltas: Sequence[float],
    *,
    alpha: float = 0.05,
    range_bound: float = 2.0,
) -> float:
    """Maurer-Pontil empirical Bernstein confidence radius for bounded deltas.

    For i.i.d. observations in ``[-R/2, R/2]`` (span ``R = range_bound``;
    default ``2.0`` since ``u_cand, u_inc in [0, 1]`` implies deltas lie in
    ``[-1, +1]``), returns
    ``sqrt(2 * s^2 * log(2/alpha) / n) + 7 * R * log(2/alpha) / (3 * (n - 1))``.
    """
    values = np.asarray([float(delta) for delta in deltas], dtype=float)
    n = int(values.size)
    if n <= 1:
        return float(max(0.0, range_bound))
    clean_alpha = max(1e-9, min(0.999999, float(alpha)))
    log_term = math.log(2.0 / clean_alpha)
    sample_var = float(np.var(values, ddof=1))
    span = max(1e-9, float(range_bound))
    return float(
        math.sqrt(max(0.0, 2.0 * sample_var * log_term / float(n)))
        + (7.0 * span * log_term) / (3.0 * float(n - 1))
    )


def studentized_bootstrap_ci(
    deltas: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 1_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Studentized bootstrap (percentile-t) ``(mean, lcb, ucb)`` over paired deltas."""
    values = np.asarray([float(delta) for delta in deltas], dtype=float)
    n = int(values.size)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean_delta = float(values.mean())
    if n == 1 or resamples <= 0:
        return (mean_delta, mean_delta, mean_delta)
    std = float(np.std(values, ddof=1))
    if std <= 1e-12:
        return (mean_delta, mean_delta, mean_delta)
    se = std / math.sqrt(float(n))
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, n, size=(int(resamples), n))
    samples = values[indices]
    b_means = samples.mean(axis=1)
    b_stds = samples.std(axis=1, ddof=1)
    b_ses = np.maximum(b_stds / math.sqrt(float(n)), 1e-9)
    t_stats = (b_means - mean_delta) / b_ses
    alpha = (1.0 - max(0.0, min(1.0, float(confidence)))) / 2.0
    t_low = float(np.quantile(t_stats, alpha))
    t_high = float(np.quantile(t_stats, 1.0 - alpha))
    return (mean_delta, mean_delta - t_high * se, mean_delta - t_low * se)


@dataclass(frozen=True)
class PairedRaceDecision:
    """Sequential paired racing (SPRT-style) stopping verdict."""

    status: Literal["continue", "accept", "reject"]
    deals_evaluated: int
    stage: int
    mean_delta: float
    lcb: float
    ucb: float
    radius: float
    min_effect: float
    method: str = "empirical_bernstein"

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "deals_evaluated": int(self.deals_evaluated),
            "stage": int(self.stage),
            "mean_delta": float(self.mean_delta),
            "lcb": float(self.lcb),
            "ucb": float(self.ucb),
            "radius": float(self.radius),
            "min_effect": float(self.min_effect),
            "method": self.method,
        }


def evaluate_paired_race(
    deltas: Sequence[float],
    *,
    schedule: Sequence[int] = (4, 8, 16),
    alpha: float = 0.05,
    min_effect: float = 0.0,
    range_bound: float = 2.0,
    method: Literal["empirical_bernstein", "studentized_bootstrap"] = "empirical_bernstein",
    seed: int = 0,
) -> PairedRaceDecision:
    """Decides ``accept``, ``reject``, or ``continue`` in sequential paired racing.

    Uses union-bound alpha spending ``alpha / len(schedule)`` across the racing
    checkpoints (default ``m_0=4 -> m_1=8 -> m_2=16``).
    """
    values = [float(d) for d in deltas]
    n = len(values)
    stages = sorted({max(1, int(m)) for m in schedule}) or [4, 8, 16]
    stage_idx = 0
    for idx, checkpoint in enumerate(stages):
        if n >= checkpoint:
            stage_idx = idx
    if n == 0:
        return PairedRaceDecision(
            status="continue",
            deals_evaluated=0,
            stage=0,
            mean_delta=0.0,
            lcb=-range_bound,
            ucb=range_bound,
            radius=range_bound,
            min_effect=float(min_effect),
            method=method,
        )
    mean_delta = float(np.mean(values))
    stage_alpha = max(1e-9, float(alpha) / float(len(stages)))
    if method == "studentized_bootstrap":
        _mean, lcb, ucb = studentized_bootstrap_ci(
            values, confidence=1.0 - stage_alpha, seed=seed
        )
        radius = max(abs(mean_delta - lcb), abs(ucb - mean_delta))
    else:
        radius = empirical_bernstein_radius(
            values, alpha=stage_alpha, range_bound=range_bound
        )
        lcb = mean_delta - radius
        ucb = mean_delta + radius

    threshold = float(min_effect)
    if lcb > threshold:
        status: Literal["continue", "accept", "reject"] = "accept"
    elif ucb < threshold:
        status = "reject"
    elif n >= stages[-1]:
        status = "accept" if mean_delta > threshold else "reject"
    else:
        status = "continue"

    return PairedRaceDecision(
        status=status,
        deals_evaluated=n,
        stage=stage_idx,
        mean_delta=mean_delta,
        lcb=float(lcb),
        ucb=float(ucb),
        radius=float(radius),
        min_effect=threshold,
        method=method,
    )


__all__ = [
    "PairedComparisonReport",
    "PairedRaceDecision",
    "compare_deal_outcomes",
    "empirical_bernstein_radius",
    "evaluate_paired_race",
    "mcnemar_paired_p",
    "paired_bootstrap_ci",
    "paired_sign_flip_p",
    "studentized_bootstrap_ci",
]
