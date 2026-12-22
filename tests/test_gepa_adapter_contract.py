from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.optimizers.local_pareto import LocalParetoBackend
from counterarc.optimizers.protocol import (
    BatchEvalResult,
    OptimizationConfig,
    ReflectiveCase,
    ScenarioResult,
)
from counterarc.runtime.genome import GEN0_GENOME


def _evaluate_generation(genome, scenarios):
    generation = genome.generation
    results = [
        ScenarioResult(
            scenario_id=str(scenario),
            score=0.5 + 0.1 * generation,
            objectives={"good": 0.5 + 0.1 * generation, "evil": 0.5 + 0.05 * generation},
            reflective_cases=(
                ReflectiveCase(
                    case_id=f"case-{generation}",
                    target_slot="likelihood_modulator.py",
                    category="calibration",
                    summary="Recalibrate the likelihood features.",
                ),
            ),
            trajectory={"generation": generation},
        )
        for scenario in scenarios
    ]
    return BatchEvalResult.from_scenarios(genome.genome_id, results)


def test_local_pareto_backend_runs_multigeneration_evolution(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(archive=archive)
    backend = LocalParetoBackend(proposer, archive=archive)
    result = backend.optimize(
        GEN0_GENOME,
        _evaluate_generation,
        config=OptimizationConfig(
            generations=3,
            scenarios=("s1", "s2"),
            target_slots=("likelihood_modulator.py", "strategic_playbook.md"),
        ),
    )
    assert result.generations_completed == 3
    assert len(result.history) == 4
    assert result.pareto_front
    assert result.champion.generation == 3
    assert result.archive_root == str(archive.root)
    assert len(archive.ledger()) == 4
    assert all(record.archive_ref for record in result.history)
    assert archive.list_pareto_elites()


def test_local_pareto_backend_selects_champion_on_val_scenarios(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(archive=archive)
    backend = LocalParetoBackend(proposer, archive=archive)

    def eval_overfit(genome, scenarios):
        gen = genome.generation
        is_val = any(str(s).startswith("v") for s in scenarios)
        # Generation 1 generalizes best on val; generation 2 overfits train.
        if is_val:
            score = {0: 0.40, 1: 0.85, 2: 0.50}.get(gen, 0.50)
        else:
            score = 0.50 + 0.20 * gen
        return BatchEvalResult.from_scenarios(
            genome.genome_id,
            [
                ScenarioResult(
                    scenario_id=str(s),
                    score=score,
                    objectives={"win_rate": score},
                    reflective_cases=(
                        ()
                        if is_val
                        else (
                            ReflectiveCase(
                                case_id=f"c-{gen}",
                                target_slot="strategic_playbook.md",
                                category="tactics",
                                summary="Refine cover.",
                            ),
                        )
                    ),
                )
                for s in scenarios
            ],
        )

    result = backend.optimize(
        GEN0_GENOME,
        eval_overfit,
        config=OptimizationConfig(
            generations=2,
            scenarios=("s1", "s2"),
            val_scenarios=("v1",),
            target_slots=("strategic_playbook.md",),
        ),
    )
    assert result.champion.generation == 1
    assert result.best.score == pytest.approx(0.85)
    assert result.best.metadata["train_score"] == pytest.approx(0.70)


@dataclass
class _MockEvaluationBatch:
    outputs: list[Any]
    scores: list[float]
    trajectories: list[Any] | None = None
    objective_scores: list[dict[str, float]] | None = None
    num_metric_calls: int | None = None


def test_gepa_adapter_contract_against_mock_shim(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from counterarc.optimizers.gepa_backend import GepaEvolutionBackend

    gepa = types.ModuleType("gepa")
    api = types.ModuleType("gepa.api")
    core = types.ModuleType("gepa.core")
    adapter_module = types.ModuleType("gepa.core.adapter")
    adapter_module.EvaluationBatch = _MockEvaluationBatch  # type: ignore[attr-defined]

    calls: dict[str, Any] = {}

    def fake_optimize(
        *,
        seed_candidate: dict[str, str],
        trainset: list[Any],
        valset: list[Any],
        adapter: Any,
        max_metric_calls: int,
        seed: int,
        **kwargs: Any,
    ) -> Any:
        _ = (max_metric_calls, seed, kwargs)
        calls["seed"] = seed_candidate
        calls["valset"] = list(valset)
        batch = adapter.evaluate(trainset, seed_candidate, capture_traces=True)
        dataset = adapter.make_reflective_dataset(
            seed_candidate, batch, ["likelihood_modulator.py"]
        )
        proposal = adapter.propose_new_texts(
            seed_candidate, dataset, ["likelihood_modulator.py"]
        )
        child = dict(seed_candidate)
        child.update(proposal)
        batch2 = adapter.evaluate(trainset, child, capture_traces=True)
        return SimpleNamespace(
            candidates=[seed_candidate, child],
            val_aggregate_scores=[0.5, 0.6],
            parents=[[], [0]],
            val_aggregate_subscores=[{"good": 0.5}, {"good": 0.6}],
            total_metric_calls=len(trainset) * 2,
            batch_sizes=(len(batch.scores), len(batch2.scores)),
        )

    api.optimize = fake_optimize  # type: ignore[attr-defined]
    core.adapter = adapter_module  # type: ignore[attr-defined]
    gepa.api = api  # type: ignore[attr-defined]
    gepa.core = core  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gepa", gepa)
    monkeypatch.setitem(sys.modules, "gepa.api", api)
    monkeypatch.setitem(sys.modules, "gepa.core", core)
    monkeypatch.setitem(sys.modules, "gepa.core.adapter", adapter_module)

    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(archive=archive)
    backend = GepaEvolutionBackend(proposer, archive=archive)
    result = backend.optimize(
        GEN0_GENOME,
        _evaluate_generation,
        config=OptimizationConfig(
            generations=2,
            scenarios=("s1", "s2"),
            val_scenarios=("v1", "v2"),
        ),
    )
    assert calls["seed"]
    assert calls["valset"] == ["v1", "v2"]
    assert len(result.history) == 2
    assert result.champion.genome_id
    assert result.archive_root == str(archive.root)
    assert archive.ledger()


def test_gepa_backend_has_all_adapter_hooks() -> None:
    from counterarc.optimizers.gepa_backend import GepaEvolutionBackend

    proposer = MetaHarnessProposer()
    backend = GepaEvolutionBackend(proposer)
    assert callable(backend.evaluate)
    assert callable(backend.make_reflective_dataset)
    assert callable(backend.propose_new_texts)
    assert callable(backend.optimize)


def test_gepa_adapter_contract_against_installed_gepa(tmp_path: Path) -> None:
    pytest.importorskip("gepa")
    from counterarc.optimizers.gepa_backend import GepaEvolutionBackend

    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(archive=archive)
    backend = GepaEvolutionBackend(proposer, archive=archive)
    result = backend.optimize(
        GEN0_GENOME,
        _evaluate_generation,
        config=OptimizationConfig(
            generations=1,
            scenarios=("s1",),
            target_slots=("likelihood_modulator.py",),
            max_metric_calls=4,
        ),
    )
    assert len(result.history) >= 1
    assert result.champion.genome_id
    assert archive.ledger()
