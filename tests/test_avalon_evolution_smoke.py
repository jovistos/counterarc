from __future__ import annotations

import json
from pathlib import Path

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.core.genome_schema import GEN0_GENOME
from counterarc.optimizers.local_pareto import LocalParetoBackend
from counterarc.optimizers.protocol import OptimizationConfig
from counterarc.suite.harness import BenchmarkSuite
from counterarc.suite.registry import PluginRegistry


def test_avalon_pareto_evolution_smoke_with_archive(tmp_path: Path) -> None:
    package = PluginRegistry().get("avalon")
    suite = BenchmarkSuite(package, seed=0, concurrency=1)
    presets = package.load_presets("5p_standard", 1, 0)
    assert presets
    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(archive=archive)
    backend = LocalParetoBackend(proposer, archive=archive)

    def evaluate(genome, scenarios):
        return suite.evaluate_batch(
            genome,
            scenarios,
            mode="crossplay",
            opponent_name="naive",
        )

    result = backend.optimize(
        GEN0_GENOME,
        evaluate,
        config=OptimizationConfig(
            generations=1,
            scenarios=tuple(presets),
            target_slots=suite.effective_target_slots(presets, None),
        ),
    )
    assert result.generations_completed == 1
    assert len(result.history) == 2
    assert result.pareto_front
    assert len(archive.ledger()) == 2
    assert archive.list_pareto_elites()
    champion = json.loads(json.dumps(result.best.as_dict()))
    assert champion["genome_id"]
    assert (archive.root / "candidates").is_dir()
