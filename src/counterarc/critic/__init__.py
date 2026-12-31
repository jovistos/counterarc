"""Critic layer: public-API epistemic post-mortems and hindsight counterfactuals."""

from __future__ import annotations

from counterarc.core.genome import ReflectiveCase

from .counterfactual import (
    hindsight_best_action,
    hindsight_counterfactual_cases,
    hindsight_score_candidate,
    score_belief_eval_specs,
)
from .postmortem import (
    CritiqueReport,
    EpistemicCritic,
)

__all__ = [
    "CritiqueReport",
    "EpistemicCritic",
    "ReflectiveCase",
    "hindsight_best_action",
    "hindsight_counterfactual_cases",
    "hindsight_score_candidate",
    "score_belief_eval_specs",
]
