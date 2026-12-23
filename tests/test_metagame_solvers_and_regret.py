from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from counterarc.core.genome_schema import GEN0_GENOME, HarnessGenome
from counterarc.core.topology import GameTopology
from counterarc.league.metagame import (
    MaxEntropyCCESolver,
    MetaGameLeague,
    ZeroSumMinimaxSolver,
)
from counterarc.league.regret import UnilateralRegretEvaluator
from counterarc.league.rotation import (
    FactionSwapDesign,
    FocalFactionRotationDesign,
    auto_rotation_design,
    candidate_faction,
    candidate_seats,
)
from counterarc.league.stats import (
    mcnemar_paired_p,
    paired_bootstrap_ci,
    paired_sign_flip_p,
    two_sided_mcnemar_p,
)


def test_zero_sum_minimax_solver_matching_and_coordination() -> None:
    equilibrium = ZeroSumMinimaxSolver().solve(
        [[1.0, 0.0], [0.0, 1.0]], policy_ids=("row", "col")
    )
    assert equilibrium.policy_ids == ("row", "col")
    assert sum(equilibrium.weights) == pytest.approx(1.0)
    assert equilibrium.weights[0] == pytest.approx(0.5, abs=1e-8)
    assert equilibrium.value == pytest.approx(0.5, abs=1e-8)
    assert equilibrium.regret_bound <= 1e-8


def test_max_entropy_cce_solver_satisfies_incentive_constraints() -> None:
    payoff = np.array(
        [[0.8, 0.2, 0.3], [0.1, 0.7, 0.4], [0.5, 0.5, 0.9]], dtype=float
    )
    equilibrium = MaxEntropyCCESolver().solve(
        payoff, policy_ids=("a", "b", "c")
    )
    assert equilibrium.solver_kind == "max_entropy_cce"
    assert equilibrium.joint_distribution is not None
    sigma = equilibrium.joint_distribution
    assert sigma.shape == (3, 3)
    assert sigma.min() >= -1e-9
    assert sigma.sum() == pytest.approx(1.0)
    assert sum(equilibrium.weights) == pytest.approx(1.0)
    deviation = sigma @ payoff.T
    current = np.sum(sigma * payoff, axis=1)
    regret = float(np.max(deviation - current[:, None]))
    assert regret <= equilibrium.regret_bound + 1e-6
    assert equilibrium.regret_bound <= 1e-5
    assert 0.0 <= equilibrium.value <= 1.0


def test_rotation_designs_are_topology_dispatched() -> None:
    two = GameTopology(
        payoff_kind="team_zero_sum",
        factions=("alpha", "beta"),
        seat_factions={"s0": "alpha", "s1": "beta"},
    )
    three = GameTopology(
        payoff_kind="general_sum",
        factions=("A", "B", "C"),
        seat_factions={"s1": "A", "s2": "B", "s3": "C"},
    )
    assert isinstance(auto_rotation_design(two), FactionSwapDesign)
    assert isinstance(auto_rotation_design(three), FocalFactionRotationDesign)
    swap = auto_rotation_design(two).rotations(
        two, candidate_policy_id="cand", opponent_policy_id="opp"
    )
    focal = auto_rotation_design(three).rotations(
        three, candidate_policy_id="cand", opponent_policy_id="opp"
    )
    assert len(swap) == 2
    assert {candidate_faction(rotation) for rotation in swap} == {"alpha", "beta"}
    assert len(focal) == 3
    assert {candidate_faction(rotation) for rotation in focal} == {"A", "B", "C"}
    for rotation in focal:
        assert len(candidate_seats(rotation)) == 1
    with pytest.raises(ValueError):
        FactionSwapDesign().rotations(
            three, candidate_policy_id="cand", opponent_policy_id="opp"
        )
    with pytest.raises(ValueError):
        FocalFactionRotationDesign().rotations(
            GameTopology(
                payoff_kind="zero_sum",
                factions=("only",),
                seat_factions={"s0": "only"},
            ),
            candidate_policy_id="cand",
            opponent_policy_id="opp",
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


@dataclass
class _FakeAggregate:
    mean_normalized_utility: float
    mean_raw_utility: float
    games: int = 1


@dataclass
class _FakeSummary:
    candidate_by_faction: dict[str, _FakeAggregate] = field(default_factory=dict)


def test_unilateral_regret_evaluator_uses_custom_mutator() -> None:
    utilities = {
        "base": {
            "alpha": (0.5, 2.0),
            "beta": (0.4, 1.0),
        },
        "mutant_0": {
            "alpha": (0.7, 3.0),
            "beta": (0.4, 1.0),
        },
        "mutant_1": {
            "alpha": (0.5, 2.0),
            "beta": (0.6, 2.0),
        },
    }

    def evaluate_profile(genome: HarnessGenome) -> _FakeSummary:
        return _FakeSummary(
            candidate_by_faction={
                faction: _FakeAggregate(normalized, raw)
                for faction, (normalized, raw) in utilities[genome.genome_id].items()
            }
        )

    def mutator(genome: HarnessGenome, index: int) -> HarnessGenome:
        _ = genome
        return HarnessGenome(
            genome_id=f"mutant_{index}",
            slots=GEN0_GENOME.slots,
        )

    baseline = HarnessGenome(genome_id="base", slots=GEN0_GENOME.slots)
    evaluator = UnilateralRegretEvaluator(
        evaluate_profile, mutator=mutator, max_mutations=2
    )
    report = evaluator.evaluate(baseline)
    assert report.baseline_utilities == {"alpha": 0.5, "beta": 0.4}
    assert report.best_response_utilities == {"alpha": 0.7, "beta": 0.6}
    assert report.regret_by_faction == pytest.approx({"alpha": 0.2, "beta": 0.2})
    assert report.approx_nash_conv == pytest.approx(0.4)
    assert report.approx_nash_conv_raw == pytest.approx(2.0)
    assert report.best_response_policy_ids["alpha"] == "mutant_0"
    assert report.best_response_policy_ids["beta"] == "mutant_1"


class _FakeProposer:
    def propose(
        self,
        *,
        genome: HarnessGenome,
        cases: object,
        target_slots: object,
        generation: int = 0,
    ) -> dict[str, str]:
        _ = (cases, target_slots)
        return {"strategic_playbook.md": f"variant {generation}"}

    def __call__(self) -> None:  # pragma: no cover - protocol shape
        return None


def test_unilateral_regret_evaluator_uses_proposer() -> None:
    def evaluate_profile(genome: HarnessGenome) -> _FakeSummary:
        _ = genome
        return _FakeSummary(
            candidate_by_faction={
                "alpha": _FakeAggregate(0.5, 1.0),
            }
        )

    baseline = HarnessGenome(genome_id="base", slots=GEN0_GENOME.slots)
    evaluator = UnilateralRegretEvaluator(
        evaluate_profile,
        proposer=_FakeProposer(),
        target_slots=("strategic_playbook.md",),
        max_mutations=2,
    )
    report = evaluator.evaluate(baseline)
    assert len(report.mutant_genome_ids) == 2
    assert all(identifier.startswith("base_br") for identifier in report.mutant_genome_ids)
    assert report.approx_nash_conv == 0.0


def test_meta_game_league_selects_anchor_when_unobserved() -> None:
    league = MetaGameLeague(
        payoff_kind="zero_sum", anchor_policy_ids=("naive",)
    )
    for policy_id in ("naive", "candidate_a", "candidate_b"):
        league.add_policy(policy_id)
    selected = league.select_matchup_opponents(
        exclude=("candidate_a",), max_support=2
    )
    assert selected[0] == "naive"
    assert "candidate_a" not in selected

    league.record_evaluation(
        focal_policy_id="candidate_b",
        opponent_policy_id="naive",
        candidate_by_faction={
            "alpha": _FakeAggregate(0.8, 1.0),
        },
        opponent_mean_normalized_utility=0.2,
    )
    assert league.has_observations
    assert set(league.equilibrium_weights()) == set(league.policy_ids)
    assert sum(league.equilibrium_weights().values()) == pytest.approx(1.0)


def test_meta_game_league_round_trip() -> None:
    league = MetaGameLeague(
        payoff_kind="general_sum",
        baseline_utility=0.4,
        anchor_policy_ids=("naive",),
    )
    league.add_policy("naive")
    league.add_policy("candidate")
    league.record_payoff(
        faction="FRANCE",
        focal_policy_id="candidate",
        opponent_policy_id="naive",
        focal_utility=0.7,
        opponent_utility=0.3,
    )
    restored = MetaGameLeague.from_dict(league.to_dict())
    assert restored.policy_ids == league.policy_ids
    assert np.allclose(
        restored.payoffs_by_faction["FRANCE"],
        league.payoffs_by_faction["FRANCE"],
    )
    assert restored.counts_by_faction["FRANCE"].tolist() == league.counts_by_faction[
        "FRANCE"
    ].tolist()


def test_evaluation_summary_mcnemar_pairs_by_deal_not_rotation() -> None:
    from counterarc.core.match import MatchRecord
    from counterarc.league.anti_cipher import AntiCipherReport
    from counterarc.league.runner import (
        DealEvaluationResult,
        EvaluationSummary,
        PopulationAggregate,
        RotationGameRecord,
    )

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


def test_unilateral_regret_reports_best_response_genomes() -> None:
    utilities = {
        "base": {"alpha": (0.5, 2.0), "beta": (0.4, 1.0)},
        "mutant_0": {"alpha": (0.7, 3.0), "beta": (0.4, 1.0)},
        "mutant_1": {"alpha": (0.5, 2.0), "beta": (0.6, 2.0)},
    }

    def evaluate_profile(genome: HarnessGenome) -> _FakeSummary:
        return _FakeSummary(
            candidate_by_faction={
                faction: _FakeAggregate(normalized, raw)
                for faction, (normalized, raw) in utilities[genome.genome_id].items()
            }
        )

    def mutator(genome: HarnessGenome, index: int) -> HarnessGenome:
        _ = genome
        return HarnessGenome(
            genome_id=f"mutant_{index}", slots=GEN0_GENOME.slots
        )

    baseline = HarnessGenome(genome_id="base", slots=GEN0_GENOME.slots)
    report = UnilateralRegretEvaluator(
        evaluate_profile, mutator=mutator, max_mutations=2
    ).evaluate(baseline)
    assert report.best_genome_by_faction["alpha"].genome_id == "mutant_0"
    assert report.best_genome_by_faction["beta"].genome_id == "mutant_1"
    assert report.best_response_genome is not None
    assert report.best_response_genome.genome_id == "mutant_0"
    payload = report.as_dict()
    assert payload["best_response_genome"]["genome_id"] == "mutant_0"
    assert payload["best_genome_by_faction"]["beta"]["genome_id"] == "mutant_1"


def test_meta_game_league_running_mean_uses_counts_and_transpose_opponent() -> None:
    league = MetaGameLeague(payoff_kind="zero_sum")
    league.add_policy("candidate")
    league.add_policy("naive")
    league.record_payoff(
        faction="alpha",
        focal_policy_id="candidate",
        opponent_policy_id="naive",
        focal_utility=0.6,
        opponent_utility=0.4,
    )
    league.record_payoff(
        faction="alpha",
        focal_policy_id="candidate",
        opponent_policy_id="naive",
        focal_utility=0.8,
        opponent_utility=0.2,
    )
    assert league.counts_by_faction["alpha"][0, 1] == 2
    assert league.payoffs_by_faction["alpha"][0, 1] == pytest.approx(0.7)
    assert league.counts_by_faction["alpha"][1, 0] == 2
    assert league.payoffs_by_faction["alpha"][1, 0] == pytest.approx(0.3)

    asymmetric = MetaGameLeague(payoff_kind="general_sum")
    asymmetric.add_policy("candidate")
    asymmetric.add_policy("naive")
    asymmetric.record_evaluation(
        focal_policy_id="candidate",
        opponent_policy_id="naive",
        candidate_by_faction={
            "alpha": _FakeAggregate(0.8, 1.0),
            "beta": _FakeAggregate(0.4, 1.0),
        },
        opponent_mean_normalized_utility=0.5,
        opponent_by_faction={
            "alpha": _FakeAggregate(0.2, 0.0),
            "beta": _FakeAggregate(0.9, 0.0),
        },
    )
    assert asymmetric.payoffs_by_faction["alpha"][0, 1] == pytest.approx(0.8)
    assert asymmetric.counts_by_faction["alpha"][1, 0] == 0
    assert asymmetric.payoffs_by_faction["beta"][0, 1] == pytest.approx(0.4)
    assert asymmetric.counts_by_faction["beta"][1, 0] == 0
    # Only when naive is evaluated as focal in alpha/beta are its entries filled.
    asymmetric.record_evaluation(
        focal_policy_id="naive",
        opponent_policy_id="candidate",
        candidate_by_faction={
            "alpha": _FakeAggregate(0.2, 0.0),
            "beta": _FakeAggregate(0.9, 0.0),
        },
        opponent_mean_normalized_utility=0.5,
    )
    assert asymmetric.payoffs_by_faction["alpha"][1, 0] == pytest.approx(0.2)
    assert asymmetric.payoffs_by_faction["beta"][1, 0] == pytest.approx(0.9)
