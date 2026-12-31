from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from counterarc.core.calibration import (
    CalibrationEvaluator,
    GroundTruthTarget,
)
from counterarc.core.qbr import QuantalLikelihoodSynthesizer


class FakeBeliefView:
    def __init__(self, focal_id: str, marginals: dict[str, dict[str, float]]) -> None:
        self.focal_id = focal_id
        self._marginals = marginals

    def marginals(self, space: str = "focal") -> dict[str, dict[str, float]]:
        _ = space
        return {entity: dict(values) for entity, values in self._marginals.items()}

    def group_marginals(self, target_labels: Any, *, space: str = "focal") -> dict[str, float]:
        _ = (target_labels, space)
        return {}

    def prob_subset_count(
        self,
        entities: Sequence[str],
        target_labels: Any,
        *,
        min_count: int = 0,
        max_count: int | None = None,
        space: str = "focal",
    ) -> float:
        _ = (entities, target_labels, min_count, max_count, space)
        return 0.0

    def entropies(self) -> dict[str, float]:
        return {"public": 0.0, "focal": 0.0}

def test_quantal_likelihood_synthesizer_softmax_and_renormalization() -> None:
    synthesizer = QuantalLikelihoodSynthesizer()
    utilities = {
        "raise": {"strong": 1.0, "weak": 0.0},
        "fold": {"strong": 0.0, "weak": 1.0},
    }
    likelihoods = synthesizer.synthesize_likelihoods(
        utilities, precision=1.0, floor=1e-3
    )
    assert set(likelihoods) == {"raise", "fold"}
    for label in ("strong", "weak"):
        assert math.isclose(
            likelihoods["raise"][label] + likelihoods["fold"][label],
            1.0,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    assert likelihoods["raise"]["strong"] > likelihoods["fold"]["strong"]
    assert likelihoods["fold"]["weak"] > likelihoods["raise"]["weak"]
    assert all(value >= 1e-3 for per_label in likelihoods.values() for value in per_label.values())

def test_quantal_likelihood_synthesizer_uniform_precision_and_floor() -> None:
    synthesizer = QuantalLikelihoodSynthesizer()
    utilities = {"a": {"x": 1.0}, "b": {"x": 0.0}}
    uniform = synthesizer.synthesize_likelihoods(utilities, precision=0.0)
    assert math.isclose(uniform["a"]["x"], 0.5, abs_tol=1e-9)
    assert math.isclose(uniform["b"]["x"], 0.5, abs_tol=1e-9)
    floored = synthesizer.synthesize_likelihoods(
        utilities, precision=8.0, floor=0.2
    )
    unfloored = synthesizer.synthesize_likelihoods(
        utilities, precision=8.0, floor=1e-12
    )
    assert math.isclose(floored["a"]["x"] + floored["b"]["x"], 1.0, abs_tol=1e-9)
    assert all(value > 0.0 for value in (floored["a"]["x"], floored["b"]["x"]))
    assert min(floored["a"]["x"], floored["b"]["x"]) > min(
        unfloored["a"]["x"], unfloored["b"]["x"]
    )
    assert synthesizer.synthesize_likelihoods({}) == {}

def test_calibration_proper_scores_and_ece() -> None:
    evaluator = CalibrationEvaluator()
    view = FakeBeliefView("p0", {"p1": {"alpha": 0.8, "beta": 0.2}})
    points = evaluator.evaluate_step(
        3,
        view,
        (GroundTruthTarget(entity_id="p1", true_labels=frozenset({"alpha"})),),
    )
    assert len(points) == 1
    point = points[0]
    assert point.step == 3
    assert point.seat_id == "p0"
    assert math.isclose(point.brier_error, 0.04, abs_tol=1e-12)
    assert math.isclose(point.log_loss, -math.log(0.8), abs_tol=1e-12)
    summary = evaluator.summary("p0")
    assert summary.brier_count == 1
    assert math.isclose(summary.brier_sum, 0.04, abs_tol=1e-12)
    assert math.isclose(summary.log_loss_sum, -math.log(0.8), abs_tol=1e-12)
    assert math.isclose(summary.ece, 0.2, abs_tol=1e-12)
    assert evaluator.points_for("p0") == (point,)

def test_calibration_excludes_self_observer_and_supports_group_targets() -> None:
    evaluator = CalibrationEvaluator()
    view = FakeBeliefView(
        "p0",
        {
            "p0": {"alpha": 1.0, "beta": 0.0},
            "p1": {"alpha": 0.5, "beta": 0.5},
        },
    )
    points = evaluator.evaluate_step(
        0,
        view,
        (
            GroundTruthTarget(entity_id="p0", true_labels=frozenset({"alpha"})),
            GroundTruthTarget(entity_id="p1", true_labels=frozenset({"alpha", "beta"})),
        ),
    )
    assert len(points) == 1
    assert math.isclose(points[0].brier_error, 0.0, abs_tol=1e-12)
    assert math.isclose(points[0].log_loss, 0.0, abs_tol=1e-12)
    assert evaluator.summary("p0").brier_count == 1

def test_calibration_multiclass_one_over_k_and_disjoint_vocab_skip() -> None:
    evaluator = CalibrationEvaluator()
    uniform_4 = FakeBeliefView(
        "p0",
        {"p1": {"r0": 0.25, "r1": 0.25, "r2": 0.25, "r3": 0.25}},
    )
    points = evaluator.evaluate_step(
        1,
        uniform_4,
        (GroundTruthTarget(entity_id="p1", true_labels=frozenset({"r0"})),),
    )
    assert len(points) == 1
    # 1/4 * ((0.75^2) + 3 * (0.25^2)) = 0.75 / 4 = 0.1875
    assert math.isclose(points[0].brier_error, 0.1875, abs_tol=1e-12)

    binary_view = FakeBeliefView("p0", {"p1": {"side_a": 0.8, "side_b": 0.2}})
    # Disjoint fine-grained target vocabulary must be skipped cleanly.
    skipped = evaluator.evaluate_step(
        2,
        binary_view,
        (GroundTruthTarget(entity_id="p1", true_labels=frozenset({"r0"})),),
    )
    assert skipped == ()
    # Coarse target overlapping binary vocabulary computes exact binary Side Brier.
    coarse = evaluator.evaluate_step(
        3,
        binary_view,
        (
            GroundTruthTarget(
                entity_id="p1", true_labels=frozenset({"r0", "r1", "side_a"})
            ),
        ),
    )
    assert len(coarse) == 1
    assert math.isclose(coarse[0].brier_error, 0.04, abs_tol=1e-12)


def test_multiclass_brier_multi_label_does_not_clamp_brier_with_eps() -> None:
    from counterarc.core.calibration import multiclass_brier_and_logloss

    brier, log_loss, samples = multiclass_brier_and_logloss(
        {"a": 0.0, "b": 0.0, "c": 1.0},
        {"a", "b"},
        eps=1e-3,
    )
    # Only log_loss should clamp p_true with eps; Brier and sample prob stay exact 0.0 -> 1.0.
    assert math.isclose(brier, 1.0, abs_tol=1e-12)
    assert samples == [(0.0, 1.0)]
    assert math.isclose(log_loss, -math.log(1e-3), abs_tol=1e-12)
