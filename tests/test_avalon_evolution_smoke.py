from __future__ import annotations

import json
from pathlib import Path

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.optimizers.local_pareto import LocalParetoBackend
from counterarc.optimizers.protocol import OptimizationConfig
from counterarc.plugins.avalon.experiment import AvalonBenchmark
from counterarc.plugins.avalon.presets import generate_presets
from counterarc.runtime.genome import GEN0_GENOME, GENOME_SLOT_NAMES


def test_multigeneration_pareto_evolution_on_avalon_stub_batches(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(archive=archive)
    backend = LocalParetoBackend(proposer, archive=archive)
    benchmark = AvalonBenchmark(opponent="naive")
    presets = generate_presets(1, scenario="self_play", variant="5p_standard")

    def evaluate(genome, scenarios):
        return benchmark.evaluate(genome, scenarios)

    result = backend.optimize(
        GEN0_GENOME,
        evaluate,
        config=OptimizationConfig(
            generations=2,
            scenarios=tuple(presets),
            target_slots=GENOME_SLOT_NAMES,
        ),
    )
    assert result.generations_completed == 2
    assert len(result.history) == 3
    assert result.pareto_front
    assert len(archive.ledger()) == 3
    assert archive.list_pareto_elites()
    champion = json.loads(json.dumps(result.best.as_dict()))
    assert champion["genome_id"]
    assert (archive.root / "candidates").is_dir()
