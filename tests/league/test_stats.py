from __future__ import annotations

import pytest

from counterarc.core.topology import GameTopology
from counterarc.league.runner import (
    DealEvaluationResult,
    EvaluationSummary,
    PopulationAggregate,
    RotationGameRecord,
)
from counterarc.league.stats import (
    compare_deal_outcomes,
    empirical_bernstein_radius,
    evaluate_paired_race,
    mcnemar_paired_p,
    paired_bootstrap_ci,
    paired_sign_flip_p,
    studentized_bootstrap_ci,
    two_sided_mcnemar_p,
)


def test_paired_statistics_edge_cases() -> None:
    assert two_sided_mcnemar_p(0, 0) == 1.0
    assert two_sided_mcnemar_p(10, 0) < 0.01
    assert mcnemar_paired_p([True, False], [False, True]) == pytest.approx(1.0)
    assert mcnemar_paired_p(
        [True, True, True, True], [False, False, False, False]
    ) < 0.25
    assert paired_bootstrap_ci([]) == (0.0, 0.0, 0.0)
    mean, low, high = paired_bootstrap_ci([1.0, 2.0, 3.0], seed=7)
    assert mean == pytest.approx(2.0)
    assert low <= mean <= high
    assert paired_bootstrap_ci([1.0, 2.0, 3.0], seed=7) == (mean, low, high)
    assert paired_sign_flip_p([1.0, 1.0]) == pytest.approx(0.5)
    assert paired_sign_flip_p([1.0, 1.0, 1.0]) == pytest.approx(0.25)
    assert paired_sign_flip_p([0.0, 0.0]) == 1.0
    assert paired_sign_flip_p([]) == 1.0

def test_evaluation_summary_mcnemar_pairs_by_deal_not_rotation() -> None:
    from counterarc.core.match import MatchRecord
    from counterarc.league.anti_cipher import AntiCipherReport

    topology = GameTopology(
        payoff_kind="team_zero_sum",
        factions=("resistance", "spies"),
        seat_factions={"s0": "resistance", "s1": "spies"},
    )
    empty_record = MatchRecord(seat_outcomes={})
    clean_cipher = AntiCipherReport(passed=True, applicable=False, score=1.0)

    def make_deal(deal_idx: int, rot0_cand_win: bool, rot1_cand_win: bool) -> DealEvaluationResult:
        rotations = (
            RotationGameRecord(
                rotation_index=0,
                assignments=(),
                record=empty_record,
                candidate_seats=("s0",),
                opponent_seats=("s1",),
                candidate_faction="resistance",
                candidate_win=rot0_cand_win,
                opponent_win=not rot0_cand_win,
                anti_cipher=clean_cipher,
                seed=deal_idx * 2,
            ),
            RotationGameRecord(
                rotation_index=1,
                assignments=(),
                record=empty_record,
                candidate_seats=("s1",),
                opponent_seats=("s0",),
                candidate_faction="spies",
                candidate_win=rot1_cand_win,
                opponent_win=not rot1_cand_win,
                anti_cipher=clean_cipher,
                seed=deal_idx * 2 + 1,
            ),
        )
        return DealEvaluationResult(
            deal_id=f"deal_{deal_idx}",
            preset={},
            topology=topology,
            rotations=rotations,
            candidate=PopulationAggregate(),
            opponent=PopulationAggregate(),
            candidate_by_faction={},
            utility_delta=0.0,
            anti_cipher=clean_cipher,
        )

    # 6 candidate 2-0 sweeps and 4 concordant 1-1 splits -> exact p = 2 * 2^-6 = 0.03125
    deals = [make_deal(i, True, True) for i in range(6)] + [
        make_deal(6 + i, True, False) for i in range(4)
    ]
    summary = EvaluationSummary.from_deals(deals)
    assert summary.mcnemar_p == pytest.approx(two_sided_mcnemar_p(6, 0))
    assert summary.mcnemar_p == pytest.approx(0.03125)

def test_compare_deal_outcomes_paired_stats() -> None:
    equal = compare_deal_outcomes([0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5])
    assert equal.mean_utility_delta == pytest.approx(0.0)
    assert equal.sign_flip_p == pytest.approx(1.0)
    better = compare_deal_outcomes(
        [0.8, 0.9, 0.85, 0.95, 0.9, 0.88],
        [0.3, 0.2, 0.25, 0.35, 0.2, 0.22],
    )
    assert better.mean_utility_delta > 0.5
    assert better.ci_low > 0.0
    assert better.sign_flip_p < 0.05

def test_paired_racing_empirical_bernstein_accept_and_reject() -> None:
    strong_pos = [0.65, 0.70, 0.68, 0.72, 0.66, 0.71, 0.69, 0.70] * 2
    dec_pos = evaluate_paired_race(
        strong_pos,
        schedule=(4, 8, 16),
        alpha=0.05,
        min_effect=0.0,
        method="studentized_bootstrap",
    )
    assert dec_pos.status == "accept"
    assert dec_pos.lcb > 0.0

    dec_pos_eb = evaluate_paired_race(
        strong_pos + [0.69, 0.70, 0.68, 0.71, 0.67, 0.70, 0.69, 0.68],
        schedule=(4, 8, 16, 24),
        alpha=0.05,
        min_effect=0.0,
        range_bound=1.0,
        method="empirical_bernstein",
    )
    assert dec_pos_eb.status == "accept"
    assert dec_pos_eb.lcb > 0.0

    strong_neg = [-0.65, -0.70, -0.68, -0.72, -0.66, -0.71, -0.69, -0.70] * 2
    dec_neg = evaluate_paired_race(
        strong_neg,
        schedule=(4, 8, 16),
        alpha=0.05,
        min_effect=0.0,
        method="studentized_bootstrap",
    )
    assert dec_neg.status == "reject"
    assert dec_neg.ucb < 0.0

    ambiguous = [0.02, -0.01, 0.03, -0.02]
    dec_cont = evaluate_paired_race(ambiguous, schedule=(4, 8, 16), alpha=0.05, min_effect=0.0)
    assert dec_cont.status == "continue"

    r_small = empirical_bernstein_radius([0.1, 0.1, 0.1, 0.1], alpha=0.05)
    r_big = empirical_bernstein_radius([-0.4, 0.4, -0.4, 0.4], alpha=0.05)
    assert r_big > r_small

    mean, lo, hi = studentized_bootstrap_ci(strong_pos, confidence=0.95, resamples=200, seed=0)
    assert lo <= mean <= hi

def test_empirical_bernstein_default_range_bound_two() -> None:
    deltas = [0.1, 0.1, 0.1, 0.1]
    r_default = empirical_bernstein_radius(deltas, alpha=0.05)
    r_one = empirical_bernstein_radius(deltas, alpha=0.05, range_bound=1.0)
    # Zero variance -> radius is pure finite-sample scale term proportional to R
    assert r_default == pytest.approx(2.0 * r_one, rel=1e-9)
