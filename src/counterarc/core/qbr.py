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


__all__ = ["QuantalLikelihoodSynthesizer"]
