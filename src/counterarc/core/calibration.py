"""Core proper-scoring-rule calibration engine.

Turns live belief posteriors into per-step Brier, logarithmic-loss, and
expected-calibration-error diagnostics.  Exposes the canonical
:func:`multiclass_brier_and_logloss` kernel shared identically by
:class:`CalibrationEvaluator` and offline OPE replay.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .epistemic_ir import BeliefView


class CalibrationPoint(BaseModel):
    """Proper-scoring-rule diagnostics for one seat at one step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: int
    seat_id: str
    brier_error: float
    log_loss: float


class GroundTruthTarget(BaseModel):
    """One hidden entity whose true label(s) are known to the evaluator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_id: str
    true_labels: frozenset[str] = Field(default_factory=frozenset)
    exclude_observer_if_self: bool = True
    weight: float = 1.0

    @field_validator("entity_id", mode="before")
    @classmethod
    def _clean_entity(cls, value: Any) -> str:
        return str(value)

    @field_validator("true_labels", mode="before")
    @classmethod
    def _clean_labels(cls, value: Any) -> frozenset[str]:
        if isinstance(value, str):
            return frozenset({value}) if value else frozenset()
        return frozenset(str(label) for label in (value or ()) if str(label))


class CalibrationSummary(BaseModel):
    """Aggregate proper-scoring diagnostics accumulated for one seat."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    brier_sum: float = 0.0
    brier_count: int = 0
    log_loss_sum: float = 0.0
    ece: float = 0.0
    sample_count: int = 0


def multiclass_brier_and_logloss(
    probs: Mapping[str, float],
    true_labels: Collection[str] | str,
    *,
    eps: float = 1e-6,
) -> tuple[float, float, list[tuple[float, float]]]:
    """Computes canonical per-class MSE Brier ``(1/K) * sum((p - y)^2)`` and log-loss.

    Equals binary half-Brier when ``K == 2`` and stays scale-invariant across
    multi-label spaces (e.g., 8-role Avalon vs 2-side coarse labels).
    """
    if isinstance(true_labels, str):
        truth = {true_labels} if true_labels else set()
    else:
        truth = {str(label) for label in true_labels if str(label)}
    clean_probs = {
        str(label): max(0.0, min(1.0, float(probability)))
        for label, probability in probs.items()
    }
    if not truth or not clean_probs or not (truth & set(clean_probs)):
        return 0.0, 0.0, []
    p_true = sum(
        probability
        for label, probability in clean_probs.items()
        if label in truth
    )
    p_true = max(0.0, min(1.0, p_true))
    if len(truth) == 1 and len(clean_probs) >= 2:
        brier = sum(
            (probability - (1.0 if label in truth else 0.0)) ** 2
            for label, probability in clean_probs.items()
        ) / float(len(clean_probs))
        samples = [
            (probability, 1.0 if label in truth else 0.0)
            for label, probability in clean_probs.items()
        ]
    else:
        brier = (p_true - 1.0) ** 2
        samples = [(p_true, 1.0)]
    log_loss = -math.log(max(eps, p_true))
    return float(brier), float(log_loss), samples


class CalibrationEvaluator:
    """Accumulates proper scores and a 10-bin expected calibration error."""

    def __init__(self, *, bins: int = 10) -> None:
        self.bins = max(1, int(bins))
        self._brier_sum: dict[str, float] = {}
        self._brier_count: dict[str, int] = {}
        self._brier_weight: dict[str, float] = {}
        self._log_loss_sum: dict[str, float] = {}
        self._samples: dict[str, list[tuple[float, float]]] = {}
        self._points: dict[str, list[CalibrationPoint]] = {}

    def evaluate_step(
        self,
        step: int,
        belief_view: BeliefView,
        targets: Sequence[GroundTruthTarget],
    ) -> tuple[CalibrationPoint, ...]:
        """Scores one seat's current belief view against the true labels."""
        seat = str(belief_view.focal_id)
        marginals = belief_view.marginals("focal")
        brier_total = 0.0
        log_loss_total = 0.0
        weight_total = 0.0
        for target in targets:
            if target.exclude_observer_if_self and target.entity_id == seat:
                continue
            if not target.true_labels:
                continue
            entity_probs = marginals.get(target.entity_id)
            if not entity_probs:
                continue
            brier, log_loss, samples = multiclass_brier_and_logloss(
                entity_probs, target.true_labels
            )
            if not samples:
                continue
            weight = float(target.weight)
            brier_total += weight * brier
            log_loss_total += weight * log_loss
            weight_total += weight
            self._samples.setdefault(seat, []).extend(samples)
        if weight_total <= 0.0:
            return ()
        self._brier_sum[seat] = self._brier_sum.get(seat, 0.0) + brier_total
        self._brier_weight[seat] = self._brier_weight.get(seat, 0.0) + weight_total
        self._brier_count[seat] = self._brier_count.get(seat, 0) + 1
        self._log_loss_sum[seat] = self._log_loss_sum.get(seat, 0.0) + log_loss_total
        point = CalibrationPoint(
            step=int(step),
            seat_id=seat,
            brier_error=brier_total / weight_total,
            log_loss=log_loss_total / weight_total,
        )
        self._points.setdefault(seat, []).append(point)
        return (point,)

    def points_for(self, seat_id: str) -> tuple[CalibrationPoint, ...]:
        return tuple(self._points.get(str(seat_id), ()))

    def summary(self, seat_id: str) -> CalibrationSummary:
        seat = str(seat_id)
        samples = self._samples.get(seat, [])
        weight = float(self._brier_weight.get(seat, 0.0))
        count = int(self._brier_count.get(seat, 0))
        raw_brier = float(self._brier_sum.get(seat, 0.0))
        raw_ll = float(self._log_loss_sum.get(seat, 0.0))
        if weight > 0.0 and count > 0:
            brier_sum = (raw_brier / weight) * float(count)
            ll_sum = (raw_ll / weight) * float(count)
        else:
            brier_sum = raw_brier
            ll_sum = raw_ll
        return CalibrationSummary(
            brier_sum=brier_sum,
            brier_count=count,
            log_loss_sum=ll_sum,
            ece=self._ece(samples),
            sample_count=len(samples),
        )

    def _ece(self, samples: Sequence[tuple[float, float]]) -> float:
        if not samples:
            return 0.0
        confidences = [0.0] * self.bins
        corrects = [0.0] * self.bins
        counts = [0] * self.bins
        for confidence, correct in samples:
            index = min(self.bins - 1, max(0, int(confidence * self.bins)))
            counts[index] += 1
            confidences[index] += float(confidence)
            corrects[index] += float(correct)
        total = float(len(samples))
        ece = 0.0
        for index in range(self.bins):
            if counts[index] == 0:
                continue
            average_confidence = confidences[index] / counts[index]
            average_correct = corrects[index] / counts[index]
            ece += (counts[index] / total) * abs(average_confidence - average_correct)
        return max(0.0, min(1.0, ece))


def ground_truth_targets(
    labels: Sequence[tuple[str, str]],
    *,
    exclude_observer_if_self: bool = True,
    weight: float = 1.0,
) -> tuple[GroundTruthTarget, ...]:
    """Convenience constructor for single-label true assignments."""
    return tuple(
        GroundTruthTarget(
            entity_id=str(entity_id),
            true_labels=frozenset({str(label)}),
            exclude_observer_if_self=exclude_observer_if_self,
            weight=weight,
        )
        for entity_id, label in labels
    )


__all__ = [
    "CalibrationEvaluator",
    "CalibrationPoint",
    "CalibrationSummary",
    "GroundTruthTarget",
    "ground_truth_targets",
    "multiclass_brier_and_logloss",
]
