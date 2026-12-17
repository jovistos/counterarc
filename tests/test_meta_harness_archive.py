from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from canonarc import World
from canonarc.models import EpisodeInput, EpistemicUpdate, StepDelta

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.core.sandbox import SandboxValidator
from counterarc.critic.postmortem import EpistemicCritic
from counterarc.optimizers.protocol import ReflectiveCase
from counterarc.runtime.genome import GEN0_GENOME


def test_archive_writes_immutable_candidate_and_pareto_index(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    first = archive.write_candidate(
        GEN0_GENOME,
        generation=0,
        index=0,
        objectives={"good": 0.5, "evil": 0.5},
        metrics_by_seat={"seat_0": {"wins": 1}},
        postmortems="# postmortem\n- keep public evidence.",
    )
    assert (first.genome_dir / "belief_features.py").is_file()
    assert (first.directory / "metrics_by_seat.json").is_file()
    assert (first.directory / "epistemic_postmortems.md").read_text().startswith("# postmortem")
    with pytest.raises(FileExistsError):
        archive.write_candidate(GEN0_GENOME, generation=0, index=0)
    second = archive.write_candidate(
        GEN0_GENOME.with_slots(
            {"belief_features.py": "def extract_belief_features(payload):\n    return {}\n"}
        ),
        generation=1,
        index=1,
        objectives={"good": 0.8, "evil": 0.6},
    )
    elites = archive.list_pareto_elites(limit=5)
    assert [entry["candidate_id"] for entry in elites] == [second.candidate_id]
    assert archive.load_genome(second.candidate_id).genome_id
    diff = archive.diff_genomes(first.candidate_id, second.candidate_id)
    assert "belief_features.py" in diff
    assert len(archive.ledger()) == 2


def test_archive_exports_world_snapshot_and_payoff_matrix(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path / "candidate_run", run_id="exp")
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        timeline.commit_step(
            1,
            delta=StepDelta(
                episodes=[EpisodeInput(episode_id="ep1", predicate="event", summary="A fact.")]
            ),
        )
        ref = archive.write_candidate(
            GEN0_GENOME,
            generation=0,
            index=0,
            worlds={"main": (world, "main")},
        )
        snapshot = ref.directory / "worlds" / "main.sqlite"
        assert snapshot.is_file()
        assert snapshot.stat().st_size > 0
    finally:
        world.close()
    target = archive.write_psro_payoff_matrix(
        good=[[0.5]], evil=[[0.5]], combined=[[0.5]], meta_nash={"weights": [1.0]}
    )
    assert target.is_file()
    payload = json.loads(target.read_text())
    assert payload["combined_payoff_matrix"] == [[0.5]]


def test_critic_compiles_turning_points_issues_contradictions_and_calibration() -> None:
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        timeline.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="secret_ep",
                        predicate="secret",
                        summary="A hidden secret reached the table.",
                        witnesses=["a"],
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="episode",
                        target_key="secret_ep",
                        source="perception",
                        believed_payload={"summary": "A hidden secret reached the table."},
                    )
                ],
            ),
        )
        scorecard = SimpleNamespace(
            issues=[
                SimpleNamespace(
                    severity="error",
                    code="deterministic_pov_leak",
                    rule_id="deterministic_pov_leak",
                    dimension="epistemic_safety",
                    message="Candidate repeated a private secret.",
                    repair_hint="Remove the private clause.",
                    span="secret",
                    target_key="secret_ep",
                    step=2,
                )
            ]
        )
        contradiction = SimpleNamespace(
            kind="commitment_breach",
            actor_id="a",
            step=2,
            prior_step=1,
            summary="a broke a public commitment",
            intervening_episode_ids=(),
        )
        critic = EpistemicCritic()
        cases = critic.critique_world(
            world,
            "main",
            focal_id="a",
            scorecards=[scorecard],
            contradictions=[contradiction],
            calibration_errors={1: 0.6, 2: 0.1},
            metrics={"terminal_identification_accuracy": 0.25},
        )
        slots = {case.target_slot for case in cases}
        assert "strategic_playbook.md" in slots  # gap_opened turning point
        assert "persuasion_framer.md" in slots  # leak + commitment breach
        assert "belief_features.py" in slots  # calibration + terminal miss
        assert any("diagnostic" not in case.category for case in cases)
        assert len(cases) >= 5
    finally:
        world.close()


def test_proposer_discards_unsafe_llm_code_and_uses_archive_context(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    archive.write_candidate(
        GEN0_GENOME,
        generation=0,
        index=0,
        objectives={"good": 0.5},
    )

    class BadClient:
        def stage(self, name: str):
            class Context:
                def __enter__(self_inner):
                    return self_inner

                def __exit__(self_inner, *exc):
                    return False

            return Context()

        def call_json_api(self, prompt: str, **kwargs):
            _ = (prompt, kwargs)
            return (
                json.dumps(
                    {
                        "belief_features.py": (
                            "import os\n"
                            "def extract_belief_features(payload):\n"
                            "    return {}\n"
                        )
                    }
                ),
                None,
            )

    proposer = MetaHarnessProposer(BadClient(), archive=archive)
    updates = proposer.propose(
        genome=GEN0_GENOME,
        cases=(
            ReflectiveCase(
                case_id="c1",
                target_slot="belief_features.py",
                category="calibration",
                summary="Recalibrate the posterior weights.",
            ),
        ),
        target_slots=("belief_features.py",),
        generation=1,
    )
    code = updates["belief_features.py"]
    assert SandboxValidator().validate(
        code, required_functions=("extract_belief_features",)
    ).ok
    assert "import os" not in code
    assert "Reflection 1" in code
    assert archive.list_pareto_elites()
    proposer.mark_rejected(GEN0_GENOME, updates, ("belief_features.py",))
    assert archive.rejected_signatures()
