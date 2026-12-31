"""End-to-end Pareto evolution smoke test with Meta-Harness archive for Leduc Hold'em."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.core.genome import HarnessGenome
from counterarc.optimizers.local_pareto import LocalParetoBackend
from counterarc.optimizers.protocol import BatchEvalResult, OptimizationConfig
from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from counterarc.suite.evaluator import MatchEvaluator
from counterarc.suite.registry import PluginRegistry


def test_leduc_pareto_evolution_smoke_with_archive(tmp_path: Path) -> None:
    package = PluginRegistry().get("leduc")
    suite = MatchEvaluator(package, seed=0, concurrency=1)
    presets = package.load_presets("train", 2, 0)
    assert presets
    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA)
    backend = LocalParetoBackend(proposer, archive=archive, schema=DEFAULT_COGNITIVE_SCHEMA)

    def evaluate(
        genome: HarnessGenome, scenarios: Sequence[Mapping[str, Any]]
    ) -> BatchEvalResult:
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
    champion = json.loads(json.dumps(result.best.model_dump(mode="json")))
    assert champion["genome_id"]
    assert (archive.root / "candidates").is_dir()
