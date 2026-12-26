"""Quantal-response behavioral likelihood synthesis (P2).

Given a payoff matrix ``u(action, latent_label)``, a quantal-response agent
chooses each action with a logit probability.  Flipping the conditioning gives
the strategic label likelihoods a single observation supports, ready for an
:class:`~counterarc.core.epistemic_ir.ActionLikelihoodOp`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping


class QuantalLikelihoodSynthesizer:
    """Computes numerically stable quantal-response action probabilities."""

    def synthesize_likelihoods(
        self,
        utilities_by_action: Mapping[str, Mapping[str, float]],
        *,
        precision: float = 3.0,
        floor: float = 1e-3,
    ) -> dict[str, dict[str, float]]:
        clean_floor = max(1e-9, min(1.0, float(floor)))
        clean_precision = max(0.0, float(precision))
        actions = [str(action) for action in utilities_by_action]
        if not actions:
            return {}
        labels = sorted(
            {
                str(label)
                for mapping in utilities_by_action.values()
                for label in mapping
            }
        )
        if not labels:
            return {action: {} for action in actions}

        likelihoods: dict[str, dict[str, float]] = {action: {} for action in actions}
        for label in labels:
            utilities = {
                action: float(utilities_by_action[action].get(label, 0.0))
                for action in actions
            }
            finite = {action: value for action, value in utilities.items() if math.isfinite(value)}
            if not finite:
                for action in actions:
                    likelihoods[action][label] = 1.0 / float(len(actions))
                continue
            peak = max(finite.values())
            weights = {
                action: math.exp(clean_precision * (value - peak))
                for action, value in finite.items()
            }
            total = sum(weights.values())
            if total <= 0.0 or not math.isfinite(total):
                for action in actions:
                    likelihoods[action][label] = 1.0 / float(len(actions))
                continue
            probabilities = {
                action: max(clean_floor, weights.get(action, 0.0) / total)
                for action in actions
            }
            normalization = sum(probabilities.values())
            for action in actions:
                likelihoods[action][label] = probabilities[action] / normalization
        return likelihoods


def quantal_frontier_distribution(
    priorities: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    *,
    tau: float,
    anchor_id: str | None = None,
    anchor_tilt: float = 0.35,
    floor: float = 1e-3,
) -> dict[str, float]:
    """Boltzmann/quantal mixing restricted strictly to genuine credal tie-sets.

    When one action strictly dominates all others (``|T| == 1``) or ``tau <= 0``,
    returns a deterministic 1-hot distribution ``{best: 1.0}`` with zero
    randomization.
    """
    if not priorities:
        return {}
    ids = [str(action_id) for action_id in priorities]
    clean_priorities: dict[str, float] = {}
    clean_bounds: dict[str, tuple[float, float]] = {}
    for aid in ids:
        p = float(priorities[aid])
        if not math.isfinite(p):
            p = 0.0
        clean_priorities[aid] = p
        raw_bound = bounds.get(aid)
        if raw_bound is not None:
            lo = float(raw_bound[0])
            hi = float(raw_bound[1])
            if not math.isfinite(lo):
                lo = p
            if not math.isfinite(hi):
                hi = p
            if lo > hi:
                lo, hi = hi, lo
            clean_bounds[aid] = (lo, hi)
        else:
            clean_bounds[aid] = (p, p)

    if len(ids) == 1:
        return {ids[0]: 1.0}

    p_star = max(clean_priorities.values())
    l_star = max(lo for lo, _hi in clean_bounds.values())
    best = max(ids, key=lambda aid: (clean_priorities[aid], aid))
    clean_tau = float(tau)
    if not math.isfinite(clean_tau) or clean_tau <= 0.0:
        if anchor_id is not None and str(anchor_id) in clean_priorities:
            target = str(anchor_id)
            if clean_priorities[target] >= p_star - 1e-12:
                return {target: 1.0}
        return {best: 1.0}

    tie_set: list[str] = []
    for aid in ids:
        lo_i, hi_i = clean_bounds[aid]
        half_width_i = 0.5 * max(0.0, hi_i - lo_i)
        tau_eff_i = min(2.0 * clean_tau, max(clean_tau, 0.5 * half_width_i))
        if hi_i >= l_star - 1e-6 and (p_star - clean_priorities[aid]) <= tau_eff_i:
            tie_set.append(aid)

    if not tie_set:
        return {best: 1.0}
    if len(tie_set) == 1:
        return {tie_set[0]: 1.0}

    beta = 1.0 / max(clean_tau, 1e-3)
    tilt = float(anchor_tilt) if math.isfinite(float(anchor_tilt)) else 0.0
    anchor = str(anchor_id) if anchor_id is not None else None
    logits = {
        aid: beta * (clean_priorities[aid] - p_star) + (tilt if aid == anchor else 0.0)
        for aid in tie_set
    }
    peak = max(logits.values())
    weights = {aid: math.exp(logits[aid] - peak) for aid in tie_set}
    total = sum(weights.values())
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / float(len(tie_set))
        return {aid: uniform for aid in tie_set}
    clean_floor = max(0.0, min(1.0 / float(len(tie_set)), float(floor)))
    probs = {aid: max(clean_floor, weights[aid] / total) for aid in tie_set}
    norm = sum(probs.values())
    return {aid: probs[aid] / norm for aid in tie_set}


__all__ = ["QuantalLikelihoodSynthesizer", "quantal_frontier_distribution"]
