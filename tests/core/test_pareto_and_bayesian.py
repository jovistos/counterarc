from __future__ import annotations

import math

import numpy as np
import pytest

from counterarc.core.bayesian import (
    label_space_tempered_update,
    tempered_bayesian_mixture,
)
from counterarc.core.calibration import multiclass_brier_and_logloss
from counterarc.core.pareto import (
    ShieldCandidate,
    credal_pareto_shield,
    pareto_front,
)
from counterarc.optimizers.local_pareto import pareto_front as candidate_pareto_front
from counterarc.optimizers.protocol import (
    BatchEvalResult,
    CandidateRecord,
    OptimizationResult,
    ScenarioResult,
    evaluate_batch_feasibility,
)
from counterarc.runtime.schema import GEN0_GENOME


def test_bayesian_mixture_preserves_zero_priors_and_post_power_floor() -> None:
    prior = np.array([0.0, 0.5, 0.5])
    labels = ("eliminated", "a", "b")
    post, weights = label_space_tempered_update(
        prior,
        labels,
        {"eliminated": 0.9, "a": 0.8, "b": 0.2},
        legal_action_count=2,
        evidence_sharpness=2.5,
        likelihood_floor=1e-6,
    )
    assert post[0] == 0.0
    assert post[1] > post[2]
    assert math.isclose(sum(weights), 1.0, rel_tol=1e-9)

    # Post-power floor prevents sharpness > 1 from underflowing below likelihood_floor.
    out = tempered_bayesian_mixture(
        np.array([1e-6]),
        np.array([1e-6]),
        np.array([1e-6]),
        mixture_weights=(0.2, 0.3, 0.5),
        evidence_sharpness=3.0,
        likelihood_floor=1e-6,
    )
    assert float(out[0]) >= 1e-6

def test_multiclass_brier_and_credal_pareto_shield_and_deb_front() -> None:
    brier, ll, samples = multiclass_brier_and_logloss({"a": 0.7, "b": 0.2, "c": 0.1}, "a")
    assert brier == pytest.approx(((0.7 - 1.0) ** 2 + 0.2**2 + 0.1**2) / 3.0)
    assert ll == pytest.approx(-math.log(0.7))
    assert len(samples) == 3

    # Catastrophic actions are filtered BEFORE dominance checks.
    cands = (
        ShieldCandidate(action_id="catastrophic_high", continuation_value=10.0, catastrophic=True),
        ShieldCandidate(action_id="safe_low", continuation_value=0.2, expected_risk=0.0),
        ShieldCandidate(action_id="safe_high", continuation_value=0.8, expected_risk=0.0),
    )
    res = credal_pareto_shield(
        cands,
        raw_policy={
            "credal_conservatism": 1.0,
            "pareto_axes": ["continuation", "safety"],
            "priority_scores": {"safe_low": 0.2, "safe_high": 0.8},
        },
    )
    assert "catastrophic_high" in res.pruned_ids
    assert res.surviving_ids == ("safe_high",)

    # Fallback priority when priority_scores is omitted matches total_value + voi_bonus
    # (never subtracting safety_value / terminal_safety_penalty or skipping voi_bonus).
    fallback_cand = ShieldCandidate(
        action_id="probe_term",
        unconditional_signal=0.25,
        continuation_value=0.55,
        expected_risk=0.40,
        expected_info_gain=0.50,
        terminal=True,
    )
    fallback_shield = credal_pareto_shield(
        (fallback_cand,),
        raw_policy={"terminal_safety_penalty": 1.0},
        focal_entropy=0.80,
        voi_weight=0.04,
        frontier_handles_voi=False,
    )
    assert fallback_shield.priority_scores["probe_term"] == pytest.approx(
        0.25 + 0.55 + 0.04 * 0.80 * 0.50
    )

    # Deb feasibility: feasible dominates infeasible even with lower score; backfill works.
    items = [
        ("infeas_hi", (0.99, 0.99), (False, 0.5)),
        ("feas_mid", (0.50, 0.50), (True, 0.0)),
        ("feas_low", (0.30, 0.30), (True, 0.0)),
    ]
    front = pareto_front(
        items,
        objectives_fn=lambda x: x[1],
        feasibility_fn=lambda x: x[2],
    )
    assert [x[0] for x in front] == ["feas_mid"]
    backfilled = pareto_front(
        items,
        objectives_fn=lambda x: x[1],
        feasibility_fn=lambda x: x[2],
        backfill_to_k=2,
    )
    assert [x[0] for x in backfilled] == ["feas_mid", "feas_low"]

def test_deb_feasibility_dominance_in_pareto_and_best() -> None:
    infeasible_high = CandidateRecord(
        candidate_id="infeasible_high",
        genome=GEN0_GENOME,
        objective_scores={"WR": 0.99, "Cal": 0.99},
        score=0.99,
        metadata={"feasible": False, "feasibility": {"total_violation": 1.0}},
    )
    infeasible_low_viol = CandidateRecord(
        candidate_id="infeasible_low_viol",
        genome=GEN0_GENOME,
        objective_scores={"WR": 0.40, "Cal": 0.40},
        score=0.40,
        metadata={"feasible": False, "feasibility": {"total_violation": 0.2}},
    )
    feasible_modest = CandidateRecord(
        candidate_id="feasible_modest",
        genome=GEN0_GENOME,
        objective_scores={"WR": 0.50, "Cal": 0.50},
        score=0.50,
        metadata={"feasible": True, "feasibility": {"total_violation": 0.0}},
    )
    # Between two infeasible candidates, smaller violation strictly dominates.
    assert [
        r.candidate_id
        for r in candidate_pareto_front([infeasible_high, infeasible_low_viol])
    ] == ["infeasible_low_viol"]
    # Feasible strictly dominates infeasible regardless of raw score.
    front = candidate_pareto_front([infeasible_high, feasible_modest])
    assert [r.candidate_id for r in front] == ["feasible_modest"]
    opt = OptimizationResult(
        initial_genome=GEN0_GENOME,
        pareto_front=(infeasible_high, feasible_modest),
        history=(infeasible_high, feasible_modest),
        generations_completed=1,
    )
    assert opt.best.candidate_id == "feasible_modest"

    batch_missing_cal = BatchEvalResult.from_scenarios(
        "g",
        (
            ScenarioResult(
                scenario_id="s0",
                score=0.9,
                objectives={"WR": 0.9},
                metadata={"calibration_missing": True},
            ),
        ),
        metadata={"anti_cipher_passed": False},
    )
    report = evaluate_batch_feasibility(batch_missing_cal)
    assert report.feasible is False
    assert "anti_cipher_failed" in report.violations
    assert "calibration_missing" in report.violations
