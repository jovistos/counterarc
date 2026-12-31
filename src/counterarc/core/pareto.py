"""Shared credal-interval Pareto shield and Deb-feasible Pareto front algorithms.

Consolidates:
1. ``credal_pareto_shield`` — shared 1:1 by ``SpeculativeSignalingPlanner`` and
   ``OfflineTraceEvaluator`` so online and offline frontier replay are exact.
2. ``pareto_front`` and ``crowding_distances`` — shared by ``TraceArchive``,
   ``LocalParetoBackend``, ``GepaEvolutionBackend``, and ``ParamsTuner`` with
   Deb's lexicographic feasibility rules enforced everywhere.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

T = TypeVar("T")

VALID_PARETO_AXES: tuple[str, ...] = ("signal", "continuation", "safety", "exploration")


def _bounded_float(value: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(value, bool) or value is None:
        return default
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(converted):
        return default
    return max(lo, min(hi, converted))


def credal_interval(
    point: float,
    lower: float,
    upper: float,
    *,
    conservatism: float,
) -> tuple[float, float]:
    """Builds a conservatism-scaled credal interval around ``point``."""
    lo_raw = min(float(point), float(lower))
    hi_raw = max(float(point), float(upper))
    low = float(point) - float(conservatism) * (float(point) - lo_raw)
    high = float(point) + float(conservatism) * (hi_raw - float(point))
    return float(low), float(high)


@dataclass(frozen=True, slots=True)
class ShieldCandidate:
    """Minimal numeric projection of an action candidate for the credal Pareto shield."""

    action_id: str
    unconditional_signal: float = 0.0
    signal_lower: float | None = None
    signal_upper: float | None = None
    continuation_value: float = 0.0
    continuation_lower: float | None = None
    continuation_upper: float | None = None
    expected_risk: float = 0.0
    expected_info_gain: float = 0.0
    terminal: bool = False
    catastrophic: bool = False

    def safety_value(self, terminal_safety_penalty: float) -> float:
        return -float(self.expected_risk) - (
            float(terminal_safety_penalty) if self.terminal else 0.0
        )

    def effective_priority(
        self,
        *,
        focal_entropy: float = 0.0,
        voi_weight: float = 0.0,
    ) -> float:
        voi_bonus = (
            float(voi_weight) * float(focal_entropy) * float(self.expected_info_gain)
            if voi_weight > 0.0
            and focal_entropy > 1e-9
            and self.expected_info_gain > 0.0
            else 0.0
        )
        return (
            float(self.unconditional_signal)
            + float(self.continuation_value)
            + voi_bonus
        )

    @classmethod
    def from_payload_dict(cls, raw: Mapping[str, Any]) -> ShieldCandidate:
        sig = float(raw.get("unconditional_signal", 0.0))
        cont = float(raw.get("continuation_value", 0.0))
        return cls(
            action_id=str(raw.get("action_id", "")),
            unconditional_signal=sig,
            signal_lower=float(raw.get("signal_lower", sig)),
            signal_upper=float(raw.get("signal_upper", sig)),
            continuation_value=cont,
            continuation_lower=float(raw.get("continuation_lower", cont)),
            continuation_upper=float(raw.get("continuation_upper", cont)),
            expected_risk=float(raw.get("expected_risk", 0.0)),
            expected_info_gain=float(raw.get("expected_info_gain", 0.0)),
            terminal=bool(raw.get("terminal_transition", raw.get("terminal", False))),
            catastrophic=bool(raw.get("catastrophic", False)),
        )


@dataclass(frozen=True, slots=True)
class CredalShieldResult:
    """Exact output of the credal-interval Pareto dominance shield."""

    surviving_ids: tuple[str, ...]
    pruned_ids: tuple[str, ...]
    priority_scores: dict[str, float]
    conservatism: float
    epsilon: float
    terminal_safety_penalty: float
    pareto_axes: tuple[str, ...]


def credal_pareto_shield(
    candidates: Sequence[ShieldCandidate],
    *,
    raw_policy: Mapping[str, Any],
    focal_entropy: float = 0.0,
    voi_weight: float = 0.0,
    frontier_handles_voi: bool = False,
) -> CredalShieldResult:
    """Applies the exact credal-interval Pareto dominance shield.

    Filters catastrophic actions before dominance checks (falling back to the
    full list only if all candidates are catastrophic), enforces mandatory
    ``continuation`` axis inclusion, applies VoI bonus when appropriate, and
    breaks ``protect_top_priority`` ties by ``(priority, action_id)``.
    """
    if not isinstance(raw_policy, Mapping):
        raise ValueError("credal shield policy must return a dict")

    eligible = [cand for cand in candidates if not cand.catastrophic]
    if not eligible:
        eligible = list(candidates)

    conservatism = _bounded_float(
        raw_policy.get("credal_conservatism", 1.0), 1.0, 0.0, 1.0
    )
    epsilon = _bounded_float(raw_policy.get("dominance_epsilon", 0.0), 0.0, 0.0, 10.0)
    terminal_safety_penalty = _bounded_float(
        raw_policy.get("terminal_safety_penalty", 1.0), 1.0, 0.0, 2.0
    )
    raw_axes = raw_policy.get("pareto_axes")
    if isinstance(raw_axes, Collection) and not isinstance(raw_axes, (str, bytes)):
        selected_axes = {
            str(axis) for axis in raw_axes if str(axis) in VALID_PARETO_AXES
        }
    else:
        selected_axes = {"signal", "continuation", "safety"}
    selected_axes.add("continuation")
    axes = tuple(axis for axis in VALID_PARETO_AXES if axis in selected_axes)
    protect_top_priority = raw_policy.get("protect_top_priority", False) is True

    priority_map: dict[str, float] = {}
    raw_scores = raw_policy.get("priority_scores")
    if isinstance(raw_scores, Mapping):
        for key, value in raw_scores.items():
            if isinstance(value, bool):
                continue
            try:
                fval = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fval):
                priority_map[str(key)] = fval

    raw_handles_voi = raw_policy.get("handles_voi")
    effective_handles_voi = (
        raw_handles_voi
        if isinstance(raw_handles_voi, bool)
        else bool(frontier_handles_voi)
    )
    effective_voi_weight = 0.0 if effective_handles_voi else voi_weight

    if effective_voi_weight > 0.0 and focal_entropy > 1e-9:
        for cand in eligible:
            if cand.expected_info_gain > 0.0 and cand.action_id in priority_map:
                priority_map[cand.action_id] += (
                    float(effective_voi_weight)
                    * float(focal_entropy)
                    * float(cand.expected_info_gain)
                )

    soft_vetoes: set[str] = set()
    raw_vetoes = raw_policy.get("soft_veto_ids")
    if isinstance(raw_vetoes, Collection) and not isinstance(raw_vetoes, (str, bytes)):
        soft_vetoes = {str(item) for item in raw_vetoes}

    intervals: list[tuple[tuple[float, float], ...]] = []
    for cand in eligible:
        signal_iv = credal_interval(
            cand.unconditional_signal,
            cand.unconditional_signal if cand.signal_lower is None else cand.signal_lower,
            cand.unconditional_signal if cand.signal_upper is None else cand.signal_upper,
            conservatism=conservatism,
        )
        continuation_iv = credal_interval(
            cand.continuation_value,
            cand.continuation_value if cand.continuation_lower is None else cand.continuation_lower,
            cand.continuation_value if cand.continuation_upper is None else cand.continuation_upper,
            conservatism=conservatism,
        )
        safety_val = cand.safety_value(terminal_safety_penalty)
        info_gain = float(cand.expected_info_gain)
        coords = {
            "signal": signal_iv,
            "continuation": continuation_iv,
            "safety": (safety_val, safety_val),
            "exploration": (info_gain, info_gain),
        }
        intervals.append(tuple(coords[axis] for axis in axes))

    undominated: list[ShieldCandidate] = []
    for idx, cand in enumerate(eligible):
        c_ivs = intervals[idx]
        dominated = False
        for jdx in range(len(eligible)):
            if idx == jdx:
                continue
            o_ivs = intervals[jdx]
            at_least = all(
                o_lo >= c_hi - epsilon
                for (c_lo, c_hi), (o_lo, o_hi) in zip(c_ivs, o_ivs, strict=True)
            )
            strictly_better = any(
                o_lo > c_hi + epsilon
                for (c_lo, c_hi), (o_lo, o_hi) in zip(c_ivs, o_ivs, strict=True)
            )
            if at_least and strictly_better:
                dominated = True
                break
        if not dominated:
            undominated.append(cand)
    if not undominated:
        undominated = list(eligible)

    if protect_top_priority and undominated:
        top = max(
            undominated,
            key=lambda cand: (
                priority_map.get(
                    cand.action_id,
                    cand.effective_priority(
                        focal_entropy=focal_entropy,
                        voi_weight=effective_voi_weight,
                    ),
                ),
                cand.action_id,
            ),
        )
        soft_vetoes.discard(top.action_id)
    if soft_vetoes:
        after_veto = [cand for cand in undominated if cand.action_id not in soft_vetoes]
        if after_veto:
            undominated = after_veto

    surviving_ids = tuple(cand.action_id for cand in undominated)
    kept_set = set(surviving_ids)
    pruned_ids = tuple(
        cand.action_id for cand in candidates if cand.action_id not in kept_set
    )
    final_priorities = {
        cand.action_id: float(
            priority_map.get(
                cand.action_id,
                cand.effective_priority(
                    focal_entropy=focal_entropy,
                    voi_weight=effective_voi_weight,
                ),
            )
        )
        for cand in undominated
    }
    return CredalShieldResult(
        surviving_ids=surviving_ids,
        pruned_ids=pruned_ids,
        priority_scores=final_priorities,
        conservatism=conservatism,
        epsilon=epsilon,
        terminal_safety_penalty=terminal_safety_penalty,
        pareto_axes=axes,
    )


def crowding_distances(
    items: Sequence[T],
    *,
    objectives_fn: Callable[[T], Sequence[float]],
) -> list[float]:
    """Computes normalized NSGA-II crowding distances across ``items``."""
    n = len(items)
    if n == 0:
        return []
    if n <= 2:
        return [1.0] * n
    vectors = [tuple(float(v) for v in objectives_fn(item)) for item in items]
    dims = max((len(vec) for vec in vectors), default=0)
    if dims == 0:
        return [1.0] * n
    distances = [0.0] * n
    for dim in range(dims):
        vals = [vec[dim] if dim < len(vec) else float("-inf") for vec in vectors]
        finite_vals = [v for v in vals if math.isfinite(v)]
        if len(finite_vals) <= 1:
            continue
        span = max(finite_vals) - min(finite_vals)
        if span <= 1e-12:
            continue
        order = sorted(range(n), key=lambda idx: vals[idx])
        distances[order[0]] = float("inf")
        distances[order[-1]] = float("inf")
        for pos in range(1, n - 1):
            prev_v = vals[order[pos - 1]]
            next_v = vals[order[pos + 1]]
            if math.isfinite(prev_v) and math.isfinite(next_v):
                distances[order[pos]] += (next_v - prev_v) / span
    return distances


def _dominates(
    other_vec: Sequence[float],
    other_feas: tuple[bool, float],
    cand_vec: Sequence[float],
    cand_feas: tuple[bool, float],
) -> bool:
    other_ok, other_viol = other_feas
    cand_ok, cand_viol = cand_feas
    if other_ok and not cand_ok:
        return True
    if cand_ok and not other_ok:
        return False
    if not cand_ok and not other_ok:
        if other_viol < cand_viol - 1e-12:
            return True
        if cand_viol < other_viol - 1e-12:
            return False
    return all(
        right >= left for left, right in zip(cand_vec, other_vec, strict=True)
    ) and any(right > left for left, right in zip(cand_vec, other_vec, strict=True))


def pareto_front(
    items: Sequence[T],
    *,
    objectives_fn: Callable[[T], Sequence[float]],
    feasibility_fn: Callable[[T], tuple[bool, float]] | None = None,
    tie_break_fn: Callable[[T], Any] | None = None,
    backfill_to_k: int | None = None,
) -> tuple[T, ...]:
    """Computes the Deb-feasible non-dominated Pareto front with optional top-k backfill."""
    if not items:
        return ()
    pool = list(items)
    vectors = [tuple(float(v) for v in objectives_fn(item)) for item in pool]
    feasibilities = [
        feasibility_fn(item) if feasibility_fn is not None else (True, 0.0)
        for item in pool
    ]

    def _non_dominated_indices(indices: Sequence[int]) -> list[int]:
        front: list[int] = []
        for idx in indices:
            dominated = False
            for jdx in indices:
                if idx == jdx:
                    continue
                if _dominates(
                    vectors[jdx], feasibilities[jdx], vectors[idx], feasibilities[idx]
                ):
                    dominated = True
                    break
            if not dominated:
                front.append(idx)
        return front

    front_indices = _non_dominated_indices(range(len(pool)))
    if tie_break_fn is not None:
        front_indices.sort(key=lambda idx: tie_break_fn(pool[idx]))

    if backfill_to_k is None:
        return tuple(pool[idx] for idx in front_indices)

    limit = max(0, int(backfill_to_k))
    if limit == 0:
        return ()

    if len(front_indices) >= limit:
        front_items = [pool[idx] for idx in front_indices]
        dists = crowding_distances(front_items, objectives_fn=objectives_fn)
        ranked = sorted(
            range(len(front_indices)),
            key=lambda pos: (
                -dists[pos],
                tie_break_fn(front_items[pos]) if tie_break_fn is not None else pos,
            ),
        )
        return tuple(front_items[pos] for pos in ranked[:limit])

    selected: list[int] = list(front_indices)
    remaining = [idx for idx in range(len(pool)) if idx not in set(selected)]
    while remaining and len(selected) < limit:
        layer = _non_dominated_indices(remaining)
        if not layer:
            break
        layer_items = [pool[idx] for idx in layer]
        dists = crowding_distances(layer_items, objectives_fn=objectives_fn)
        ranked_layer = sorted(
            range(len(layer)),
            key=lambda pos: (
                -dists[pos],
                tie_break_fn(layer_items[pos]) if tie_break_fn is not None else pos,
            ),
        )
        for pos in ranked_layer:
            if len(selected) >= limit:
                break
            selected.append(layer[pos])
        selected_set = set(selected)
        remaining = [idx for idx in remaining if idx not in selected_set]
    return tuple(pool[idx] for idx in selected)


__all__ = [
    "CredalShieldResult",
    "ShieldCandidate",
    "VALID_PARETO_AXES",
    "credal_interval",
    "credal_pareto_shield",
    "crowding_distances",
    "pareto_front",
]
