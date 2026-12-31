from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from counterarc.core.genome import (
    GenomeSchema,
    HarnessGenome,
    ReflectiveCase,
    SlotRole,
    SlotSpec,
)
from counterarc.core.ports import ProposalBatch
from counterarc.league.metagame import (
    MaxEntropyCCESolver,
    MetaGameLeague,
    ZeroSumMinimaxSolver,
)
from counterarc.league.regret import (
    OpponentTendencyDossier,
    UnilateralRegretEvaluator,
    spearman_rank_calibration,
)
from counterarc.league.runner import (
    EvaluationSummary,
    PopulationAggregate,
)
from counterarc.league.tier_b_probe import run_anti_cipher_tier_b
from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from counterarc.suite.evaluator import MatchEvaluator
from tests.conftest import build_toy_package


def _agg(normalized: float, raw: float, games: int = 1) -> PopulationAggregate:
    return PopulationAggregate(
        games=games,
        normalized_utility_sum=normalized * games,
        raw_utility_sum=raw * games,
    )

def _summary(
    candidate_by_faction: Mapping[str, PopulationAggregate],
) -> EvaluationSummary:
    return EvaluationSummary(
        candidate=PopulationAggregate(),
        opponent=PopulationAggregate(),
        candidate_by_faction=dict(candidate_by_faction),
        mcnemar_p=1.0,
        sign_flip_p=1.0,
        utility_delta_ci=(0.0, 0.0, 0.0),
        anti_cipher_passed=True,
        anti_cipher_score=1.0,
        anti_cipher_violations=(),
    )

class _FakeProposer:
    def propose(
        self,
        genome: HarnessGenome,
        cases: Sequence[ReflectiveCase] = (),
        target_slots: Sequence[str] | None = None,
        generation: int = 0,
        *,
        metadata: Mapping[str, Any] | None = None,
        archive: Any | None = None,
    ) -> ProposalBatch:
        _ = (genome, cases, target_slots, metadata, archive)
        return ProposalBatch(
            updates={"strategic_playbook.md": f"variant {generation}"}
        )

    def mark_rejected(
        self,
        genome: HarnessGenome,
        updates: Mapping[str, str],
        target_slots: Sequence[str] = (),
        *,
        reason: str = "",
        metadata: Mapping[str, Any] | None = None,
        archive: Any | None = None,
    ) -> str:
        _ = (genome, updates, target_slots, reason, metadata, archive)
        return "rej"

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

    def evaluate_profile(genome: HarnessGenome) -> EvaluationSummary:
        return _summary(
            {
                faction: _agg(normalized, raw)
                for faction, (normalized, raw) in utilities[genome.genome_id].items()
            }
        )

    def mutator(genome: HarnessGenome, index: int) -> HarnessGenome:
        return genome.with_slots(
            {
                "strategic_playbook.md": (
                    f"{genome.slots['strategic_playbook.md']}\n# mutant_{index}"
                )
            },
            genome_id=f"mutant_{index}",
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

def test_unilateral_regret_evaluator_uses_proposer() -> None:
    def evaluate_profile(genome: HarnessGenome) -> EvaluationSummary:
        _ = genome
        return _summary({"alpha": _agg(0.5, 1.0)})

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
            "alpha": _agg(0.8, 1.0),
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

def test_unilateral_regret_reports_best_response_genomes() -> None:
    utilities = {
        "base": {"alpha": (0.5, 2.0), "beta": (0.4, 1.0)},
        "mutant_0": {"alpha": (0.7, 3.0), "beta": (0.4, 1.0)},
        "mutant_1": {"alpha": (0.5, 2.0), "beta": (0.6, 2.0)},
    }

    def evaluate_profile(genome: HarnessGenome) -> EvaluationSummary:
        return _summary(
            {
                faction: _agg(normalized, raw)
                for faction, (normalized, raw) in utilities[genome.genome_id].items()
            }
        )

    def mutator(genome: HarnessGenome, index: int) -> HarnessGenome:
        return genome.with_slots(
            {
                "strategic_playbook.md": (
                    f"{genome.slots['strategic_playbook.md']}\n# br_mutant_{index}"
                )
            },
            genome_id=f"mutant_{index}",
        )

    baseline = HarnessGenome(genome_id="base", slots=GEN0_GENOME.slots)
    report = UnilateralRegretEvaluator(
        evaluate_profile, mutator=mutator, max_mutations=2
    ).evaluate(baseline)
    assert report.best_genome_by_faction["alpha"].genome_id == "mutant_0"
    assert report.best_genome_by_faction["beta"].genome_id == "mutant_1"
    assert report.best_response_genome is not None
    assert report.best_response_genome.genome_id == "mutant_0"
    payload = report.model_dump(mode="json")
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
            "alpha": _agg(0.8, 1.0),
            "beta": _agg(0.4, 1.0),
        },
        opponent_mean_normalized_utility=0.5,
        opponent_by_faction={
            "alpha": _agg(0.2, 0.0),
            "beta": _agg(0.9, 0.0),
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
            "alpha": _agg(0.2, 0.0),
            "beta": _agg(0.9, 0.0),
        },
        opponent_mean_normalized_utility=0.5,
    )
    assert asymmetric.payoffs_by_faction["alpha"][1, 0] == pytest.approx(0.2)
    assert asymmetric.payoffs_by_faction["beta"][1, 0] == pytest.approx(0.9)

def test_exploitability_evaluates_against_the_frozen_target(monkeypatch: Any) -> None:
    suite = MatchEvaluator(build_toy_package(), seed=0)
    seen_opponents: list[HarnessGenome | None] = []
    original = suite.run_crossplay

    def wrapped(
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> Any:
        seen_opponents.append(kwargs.get("opponent_genome"))
        return original(genome, presets, **kwargs)

    monkeypatch.setattr(suite, "run_crossplay", wrapped)
    target = HarnessGenome(genome_id="frozen-target", slots=GEN0_GENOME.slots)

    def mutator(genome: HarnessGenome, index: int) -> HarnessGenome:
        return genome.with_slots(
            {"strategic_playbook.md": f"mutant variant {index}"},
            genome_id=f"mutant_{index}",
            generation=genome.generation + 1,
            parent_ids=(genome.genome_id,),
        )

    report = suite.run_exploitability(
        target,
        [{"id": 0, "talk": False}],
        steps=1,
        mutator=mutator,
    )
    assert len(seen_opponents) == 2
    assert all(opponent is target for opponent in seen_opponents)
    assert report.best_genome_by_faction
    assert report.best_response_genome is not None
    assert report.best_response_genome.genome_id in {
        "frozen-target",
        "mutant_0",
    }

def test_minimax_solver_symmetric_mode_and_true_regret() -> None:
    # Noisy empirical RPS-like matrix where M + M.T != 1.0 slightly.
    noisy = np.array(
        [
            [0.52, 0.21, 0.81],
            [0.80, 0.49, 0.19],
            [0.20, 0.79, 0.51],
        ],
        dtype=float,
    )
    solver = ZeroSumMinimaxSolver()
    eq = solver.solve(noisy, policy_ids=("R", "P", "S"), symmetric=True, baseline=0.5)
    assert sum(eq.weights) == pytest.approx(1.0)
    assert eq.regret_bound == pytest.approx(0.0, abs=1e-6)
    assert eq.value == pytest.approx(0.5, abs=1e-3)

    # MetaGameLeague zero_sum solve uses symmetric=True automatically.
    league = MetaGameLeague(payoff_kind="zero_sum", baseline_utility=0.5)
    for pid in ("A", "B"):
        league.add_policy(pid)
    league.record_payoff(
        faction="alpha",
        focal_policy_id="A",
        opponent_policy_id="B",
        focal_utility=0.8,
        opponent_utility=0.25,  # slightly noisy sum 1.05
    )
    eq_league = league.solve()
    assert eq_league.weight_of("A") == pytest.approx(1.0, abs=1e-5)
    assert eq_league.regret_bound == pytest.approx(0.0, abs=1e-5)

def test_unilateral_regret_sandbox_rung0_dedup_and_heldout_selection() -> None:
    def _make_summary(scores: dict[str, float]) -> EvaluationSummary:
        return EvaluationSummary(
            candidate=PopulationAggregate(),
            opponent=PopulationAggregate(),
            candidate_by_faction={
                f: PopulationAggregate(
                    games=1, normalized_utility_sum=v, raw_utility_sum=v
                )
                for f, v in scores.items()
            },
            mcnemar_p=1.0,
            sign_flip_p=1.0,
            utility_delta_ci=(0.0, 0.0, 0.0),
            anti_cipher_passed=True,
            anti_cipher_score=1.0,
            anti_cipher_violations=(),
        )

    unsafe_code = "import os\ndef modulate_observation(payload):\n    return {}\n"
    m_overfit = GEN0_GENOME.with_slots(
        {
            "strategic_playbook.md": (
                GEN0_GENOME.slots["strategic_playbook.md"] + "\n# overfit"
            )
        },
        genome_id="m_overfit",
    )
    m_generalizes = GEN0_GENOME.with_slots(
        {
            "strategic_playbook.md": (
                GEN0_GENOME.slots["strategic_playbook.md"] + "\n# generalizes"
            )
        },
        genome_id="m_generalizes",
    )
    m_unsafe = GEN0_GENOME.with_slots(
        {"likelihood_modulator.py": unsafe_code}, genome_id="m_unsafe"
    )
    m_rung0_fail = GEN0_GENOME.with_slots(
        {
            "strategic_playbook.md": (
                GEN0_GENOME.slots["strategic_playbook.md"] + "\n# rung0_bad"
            )
        },
        genome_id="m_rung0_bad",
    )
    m_dup = GEN0_GENOME.with_slots(
        {
            "strategic_playbook.md": (
                GEN0_GENOME.slots["strategic_playbook.md"] + "\n# overfit"
            )
        },
        genome_id="m_overfit_dup",
    )
    mutants = [m_unsafe, m_rung0_fail, m_overfit, m_dup, m_generalizes]

    # 2 factions: m_overfit wins train overall (1.40 > 1.25) and wins alpha,
    # m_generalizes wins beta on train. On held-out, m_overfit collapses (0.90)
    # while m_generalizes holds up (1.35) -> best_response_genome must be m_generalizes!
    train_scores = {
        GEN0_GENOME.genome_id: {"alpha": 0.50, "beta": 0.50},
        "m_overfit": {"alpha": 0.90, "beta": 0.50},
        "m_generalizes": {"alpha": 0.50, "beta": 0.75},
    }
    heldout_scores = {
        GEN0_GENOME.genome_id: {"alpha": 0.50, "beta": 0.50},
        "m_overfit": {"alpha": 0.45, "beta": 0.45},
        "m_generalizes": {"alpha": 0.55, "beta": 0.80},
    }

    def eval_train(g: HarnessGenome) -> EvaluationSummary:
        assert g.genome_id in train_scores, f"unexpected mutant evaluated: {g.genome_id}"
        return _make_summary(train_scores[g.genome_id])

    def eval_heldout(g: HarnessGenome) -> EvaluationSummary:
        return _make_summary(heldout_scores[g.genome_id])

    evaluator = UnilateralRegretEvaluator(
        eval_train,
        mutator=lambda _g, idx: mutants[idx],
        max_mutations=len(mutants),
        schema=DEFAULT_COGNITIVE_SCHEMA,
        rung0_validator=lambda _base, cand: cand.genome_id != "m_rung0_bad",
    )
    report = evaluator.evaluate(GEN0_GENOME, evaluate_heldout=eval_heldout)

    # Unsafe, Rung-0-failing, and duplicate-hash mutants must all be excluded.
    assert report.mutant_genome_ids == ("m_overfit", "m_generalizes")
    # Held-out selection picks m_generalizes over train winner m_overfit.
    assert report.best_response_genome is not None
    assert report.best_response_genome.genome_id == "m_generalizes"
    assert report.best_response_policy_ids["alpha"] == GEN0_GENOME.genome_id
    assert report.best_response_policy_ids["beta"] == "m_generalizes"
    assert report.regret_by_faction["beta"] == pytest.approx(0.30)

def test_p0_5_exploitability_wires_schema_rung0_role_guards_and_hash_cache() -> None:
    package = build_toy_package()
    suite = MatchEvaluator(package, seed=0)

    # 1) Role-targeted adversarial cases route to their matching schema slots
    # instead of collapsing onto slots[0].
    summary = EvaluationSummary(
        deals=(),
        candidate=PopulationAggregate(
            games=2,
            normalized_utility_sum=0.8,
            brier_count=2,
            brier_sum=0.7,
            counters={"speeches": 4, "verification_sanitizations": 2},
        ),
        opponent=PopulationAggregate(games=2, normalized_utility_sum=1.2),
        candidate_by_faction={
            "alpha": PopulationAggregate(
                games=2,
                normalized_utility_sum=0.6,
                brier_count=2,
                brier_sum=0.7,
                counters={"speeches": 4, "verification_sanitizations": 2},
            )
        },
        opponent_by_faction={},
        mcnemar_p=1.0,
        sign_flip_p=1.0,
        utility_delta_ci=(0.0, 0.0, 0.0),
        anti_cipher_passed=True,
        anti_cipher_score=1.0,
        anti_cipher_violations=(),
    )
    dossier = OpponentTendencyDossier.from_summary("gen0", summary)
    cases_with_schema = dossier.to_adversarial_cases(
        DEFAULT_COGNITIVE_SCHEMA.slot_names(),
        schema=DEFAULT_COGNITIVE_SCHEMA,
    )
    resolved_slots = {
        case.resolved_slot(DEFAULT_COGNITIVE_SCHEMA) for case in cases_with_schema
    }
    assert {
        "likelihood_modulator.py",
        "leaf_evaluator.py",
        "frontier_policy.py",
    } <= resolved_slots

    # Even when schema=None on to_adversarial_cases, resolved_slot still uses target_role.
    cases_no_schema = dossier.to_adversarial_cases(
        DEFAULT_COGNITIVE_SCHEMA.slot_names(),
        schema=None,
    )
    assert {
        case.resolved_slot(DEFAULT_COGNITIVE_SCHEMA) for case in cases_no_schema
    } == resolved_slots

    # 2) Reduced custom GenomeSchema without BELIEF_MODULATOR or PERSUASION_FRAMER
    # must never crash with KeyError in regret or tier_b_probe.
    reduced_schema = GenomeSchema(
        slots={
            "custom_notes.md": SlotSpec(
                name="custom_notes.md",
                kind="markdown",
                role=SlotRole.STRATEGIC_PLAYBOOK,
                seed_content="Play solidly.",
            )
        }
    )
    reduced_cases = dossier.to_adversarial_cases(
        ("custom_notes.md",), schema=reduced_schema
    )
    assert all(c.target_slot == "custom_notes.md" for c in reduced_cases)
    reduced_genome = HarnessGenome(
        genome_id="reduced",
        slots={"custom_notes.md": "Play solidly."},
    )
    probe_res = run_anti_cipher_tier_b(
        (),
        genome=reduced_genome,
        schema=reduced_schema,
    )
    assert probe_res.passed is True

    # 3) BenchmarkSuite.run_exploitability rejects contract-invalid & Rung-0-inert
    # Python mutations via schema + Rung0BehavioralGate.
    captured_cases: list[ReflectiveCase] = []

    from counterarc.core.ports import ProposalBatch

    class _InspectingProposer:
        def propose(
            self,
            genome: HarnessGenome,
            cases: Any = (),
            target_slots: Any = None,
            generation: int = 0,
            *,
            metadata: Any = None,
            archive: Any = None,
        ) -> ProposalBatch:
            _ = (genome, target_slots, metadata, archive)
            captured_cases.extend(cases)
            if generation == 0:
                # Out-of-bounds contract return -> rejected by validate_runtime
                return ProposalBatch(
                    updates={
                        "likelihood_modulator.py": (
                            "def modulate_observation(payload):\n"
                            "    return {'strategic_bias': 999.0}\n"
                        )
                    }
                )
            if generation == 1:
                # AST-distinct dead branch -> payload-inert -> rejected by Rung-0
                return ProposalBatch(
                    updates={
                        "leaf_evaluator.py": (
                            GEN0_GENOME.slots["leaf_evaluator.py"]
                            + "\n_DEAD_CONST = 12345\n"
                        )
                    }
                )
            return ProposalBatch(
                updates={"strategic_playbook.md": "Valid markdown best response."}
            )

        def mark_rejected(
            self,
            genome: HarnessGenome,
            updates: Mapping[str, str],
            target_slots: Sequence[str] = (),
            *,
            reason: str = "",
            metadata: Mapping[str, Any] | None = None,
            archive: Any | None = None,
        ) -> str:
            _ = (genome, updates, target_slots, reason, metadata, archive)
            return "rej"

    exploit_report = suite.run_exploitability(
        GEN0_GENOME,
        [{"id": 0, "talk": False}],
        steps=3,
        proposer=_InspectingProposer(),
    )
    assert exploit_report.metadata["mutations_evaluated"] == 1

    # 4) Mutants created via baseline.with_slot(...) share baseline.genome_id;
    # ho_eval_cache must key by genome_hash so held-out evaluation runs on the mutant.
    with_slot_mutant = GEN0_GENOME.with_slot(
        "strategic_playbook.md",
        GEN0_GENOME.slots["strategic_playbook.md"] + "\nExploit heldout weakness.",
    )
    assert with_slot_mutant.genome_id == GEN0_GENOME.genome_id
    assert with_slot_mutant.genome_hash != GEN0_GENOME.genome_hash

    def _agg(u: float) -> PopulationAggregate:
        return PopulationAggregate(games=2, normalized_utility_sum=2.0 * u)

    def _mk(u_a: float, u_b: float) -> EvaluationSummary:
        return EvaluationSummary(
            deals=(),
            candidate=_agg((u_a + u_b) / 2.0),
            opponent=_agg(1.0 - (u_a + u_b) / 2.0),
            candidate_by_faction={"alpha": _agg(u_a), "beta": _agg(u_b)},
            opponent_by_faction={},
            mcnemar_p=1.0,
            sign_flip_p=1.0,
            utility_delta_ci=(0.0, 0.0, 0.0),
            anti_cipher_passed=True,
            anti_cipher_score=1.0,
            anti_cipher_violations=(),
        )

    ho_seen_hashes: list[str] = []

    def _in_sample(g: HarnessGenome) -> EvaluationSummary:
        if g.genome_hash == with_slot_mutant.genome_hash:
            return _mk(0.85, 0.75)
        return _mk(0.50, 0.50)

    def _held_out(g: HarnessGenome) -> EvaluationSummary:
        ho_seen_hashes.append(g.genome_hash)
        if g.genome_hash == with_slot_mutant.genome_hash:
            return _mk(0.80, 0.70)
        return _mk(0.50, 0.50)

    regret_ev = UnilateralRegretEvaluator(
        _in_sample, schema=DEFAULT_COGNITIVE_SCHEMA
    )
    ho_report = regret_ev.evaluate(
        GEN0_GENOME,
        mutations=(with_slot_mutant,),
        evaluate_heldout=_held_out,
    )
    assert with_slot_mutant.genome_hash in ho_seen_hashes
    assert ho_report.approx_nash_conv == pytest.approx(0.50)
    assert ho_report.best_response_genome is not None
    assert ho_report.best_response_genome.genome_hash == with_slot_mutant.genome_hash

def test_metagame_general_sum_does_not_corrupt_transpose_entry() -> None:
    league = MetaGameLeague(
        policy_ids=("p0", "p1"),
        payoff_kind="general_sum",
        baseline_utility=0.5,
    )
    cand_agg = PopulationAggregate(games=2, normalized_utility_sum=1.6)  # mean 0.8
    opp_agg = PopulationAggregate(games=4, normalized_utility_sum=1.2)   # mean 0.3
    league.record_evaluation(
        focal_policy_id="p0",
        opponent_policy_id="p1",
        candidate_by_faction={"faction_a": cand_agg},
        opponent_mean_normalized_utility=0.3,
        opponent_by_faction={"faction_a": opp_agg},
    )
    counts = league.counts_by_faction["faction_a"]
    payoffs = league.payoffs_by_faction["faction_a"]
    assert counts[0, 1] == 1
    assert payoffs[0, 1] == pytest.approx(0.8)
    # Must NOT impute (p1, p0) inside faction_a from opponents playing other factions.
    assert counts[1, 0] == 0

    # Zero-sum 2-faction games continue to record the symmetric transpose.
    zs = MetaGameLeague(
        policy_ids=("p0", "p1"),
        payoff_kind="zero_sum",
        baseline_utility=0.5,
    )
    zs.record_evaluation(
        focal_policy_id="p0",
        opponent_policy_id="p1",
        candidate_by_faction={"player_0": cand_agg},
        opponent_mean_normalized_utility=0.2,
        opponent_by_faction={"player_0": PopulationAggregate(games=2, normalized_utility_sum=0.4)},
    )
    assert zs.counts_by_faction["player_0"][0, 1] == 1
    assert zs.counts_by_faction["player_0"][1, 0] == 1

def test_exploit_dossier_heldout_and_spearman_calibration() -> None:
    def _make_summary(u_a: float, u_b: float, brier: float = 0.25) -> EvaluationSummary:
        return EvaluationSummary(
            candidate=PopulationAggregate(games=4, normalized_utility_sum=2 * (u_a + u_b)),
            opponent=PopulationAggregate(games=4, normalized_utility_sum=2 * (2.0 - u_a - u_b)),
            candidate_by_faction={
                "f0": PopulationAggregate(games=2, normalized_utility_sum=2 * u_a, brier_count=2, brier_sum=2 * brier),
                "f1": PopulationAggregate(games=2, normalized_utility_sum=2 * u_b),
            },
            mcnemar_p=1.0,
            sign_flip_p=1.0,
            utility_delta_ci=(0.0, 0.0, 0.0),
            anti_cipher_passed=True,
            anti_cipher_score=1.0,
            anti_cipher_violations=(),
        )

    dossier = OpponentTendencyDossier.from_summary("gen0", _make_summary(0.3, 0.7, brier=0.4))
    assert dossier.weakest_faction == "f0"
    cases = dossier.to_adversarial_cases(("likelihood_modulator.py", "leaf_evaluator.py"))
    assert len(cases) >= 2

    mutant = GEN0_GENOME.with_slots(
        {"strategic_playbook.md": GEN0_GENOME.slots["strategic_playbook.md"] + "\nPlay tight."},
        genome_id="mutant_br",
    )

    def _search_eval(g: HarnessGenome) -> EvaluationSummary:
        return _make_summary(0.9, 0.9) if g.genome_id == "mutant_br" else _make_summary(0.5, 0.5)

    def _heldout_eval(g: HarnessGenome) -> EvaluationSummary:
        # Simulate noisy selection collapsing on held-out split
        return _make_summary(0.55, 0.50) if g.genome_id == "mutant_br" else _make_summary(0.50, 0.50)

    ev = UnilateralRegretEvaluator(_search_eval, target_slots=("likelihood_modulator.py",))
    report = ev.evaluate(GEN0_GENOME, mutations=(mutant,), evaluate_heldout=_heldout_eval)
    assert report.metadata["heldout_validated"] is True
    assert report.metadata["in_sample_approx_nash_conv"] == pytest.approx(0.8)
    assert report.approx_nash_conv == pytest.approx(0.05)

    rho = spearman_rank_calibration([0.1, 0.3, 0.5, 0.9], [10.0, 30.0, 50.0, 90.0])
    assert rho == pytest.approx(1.0)


def test_metagame_two_faction_zero_sum_transpose_keeps_factions_pure() -> None:
    league = MetaGameLeague(
        policy_ids=("cand", "opp"),
        payoff_kind="team_zero_sum",
        baseline_utility=0.5,
    )
    # Rotation 0: cand plays Resistance (0.9), opp plays Spies (0.1) -> opponent_by_faction["Resistance"] = 0.1
    # Rotation 1: cand plays Spies (0.6), opp plays Resistance (0.4) -> opponent_by_faction["Spies"] = 0.4
    league.record_evaluation(
        focal_policy_id="cand",
        opponent_policy_id="opp",
        candidate_by_faction={
            "Resistance": _agg(0.9, 1.0),
            "Spies": _agg(0.6, 1.0),
        },
        opponent_mean_normalized_utility=0.25,
        opponent_by_faction={
            "Resistance": _agg(0.1, 0.0),
            "Spies": _agg(0.4, 0.0),
        },
    )
    res_mat = league.payoffs_by_faction["Resistance"]
    spy_mat = league.payoffs_by_faction["Spies"]

    assert res_mat[0, 1] == pytest.approx(0.9)  # cand as Resistance vs opp as Spies
    assert res_mat[1, 0] == pytest.approx(0.4)  # opp as Resistance vs cand as Spies
    assert spy_mat[0, 1] == pytest.approx(0.6)  # cand as Spies vs opp as Resistance
    assert spy_mat[1, 0] == pytest.approx(0.1)  # opp as Spies vs cand as Resistance

    comp = league._composite_payoff_matrix()
    assert comp[0, 1] == pytest.approx(0.75)
    assert comp[1, 0] == pytest.approx(0.25)
