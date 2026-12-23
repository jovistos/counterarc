from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from canonarc import World
from canonarc.models import EpisodeInput, EpistemicUpdate, StepDelta

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.core.calibration import CalibrationPoint
from counterarc.core.sandbox import SandboxValidator
from counterarc.critic.postmortem import EpistemicCritic
from counterarc.league.metagame import MetaGameLeague
from counterarc.optimizers.protocol import ReflectiveCase
from counterarc.runtime.genome import GEN0_GENOME
from counterarc.runtime.trace import (
    EpisodeCognitiveTrace,
    PreflightAttemptTrace,
    SpeechTurnTrace,
)


def test_archive_writes_immutable_candidate_and_pareto_index(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    first = archive.write_candidate(
        GEN0_GENOME,
        generation=0,
        index=0,
        objectives={"good": 0.5, "evil": 0.5},
        metrics_by_faction={"alpha": {"wins": 1}},
        postmortems="# postmortem\n- keep public evidence.",
    )
    assert (first.genome_dir / "likelihood_modulator.py").is_file()
    assert (first.directory / "metrics_by_faction.json").is_file()
    assert (first.directory / "epistemic_postmortems.md").read_text().startswith("# postmortem")
    with pytest.raises(FileExistsError):
        archive.write_candidate(GEN0_GENOME, generation=0, index=0)
    second = archive.write_candidate(
        GEN0_GENOME.with_slots(
            {"likelihood_modulator.py": "def modulate_observation(payload):\n    return {}\n"}
        ),
        generation=1,
        index=1,
        objectives={"good": 0.8, "evil": 0.6},
    )
    elites = archive.list_pareto_elites(limit=5)
    assert [entry["candidate_id"] for entry in elites] == [second.candidate_id]
    assert archive.load_genome(second.candidate_id).genome_id
    diff = archive.diff_genomes(first.candidate_id, second.candidate_id)
    assert "likelihood_modulator.py" in diff
    assert len(archive.ledger()) == 2


def test_archive_exports_world_snapshot_and_metagame_state(tmp_path: Path) -> None:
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
    league = MetaGameLeague(payoff_kind="zero_sum", anchor_policy_ids=("naive",))
    league.add_policy("naive")
    league.add_policy("candidate")
    league.record_payoff(
        faction="alpha",
        focal_policy_id="candidate",
        opponent_policy_id="naive",
        focal_utility=0.75,
    )
    target = archive.write_metagame_state(league)
    assert target.is_file()
    assert target.name == "metagame_state.json"
    payload = json.loads(target.read_text())
    assert payload["policy_ids"] == ["naive", "candidate"]
    assert payload["payoffs_by_faction"]["alpha"][1][0] == pytest.approx(0.75)
    assert archive.read_metagame_state()["payoff_kind"] == "zero_sum"


def test_critic_compiles_turning_points_preflight_contradictions_and_calibration() -> None:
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
                        participants={"a": "actor"},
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
        trace = EpisodeCognitiveTrace(
            seat_id="a",
            speech_turns=(
                SpeechTurnTrace(
                    step=2,
                    stage_id="speech",
                    channel_id="discussion",
                    scope="public",
                    discourse_posture={"commitment_budget": 2},
                    preflight_attempts=(
                        PreflightAttemptTrace(
                            draft_text="A hidden SECRET escaped.",
                            passed=False,
                            scorecard=scorecard,
                            sanitized_to="I follow the public record.",
                        ),
                    ),
                    committed_text="I follow the public record.",
                    sanitized=True,
                    emitted_commitments=2,
                ),
            ),
            self_contradictions=(contradiction,),
            calibration_points=(
                CalibrationPoint(
                    step=1, seat_id="a", brier_error=0.6, log_loss=1.6
                ),
            ),
        )
        critic = EpistemicCritic()
        report = critic.critique_episode(world, focal_id="a", cognitive_trace=trace)
        slots = {case.target_slot for case in report.cases}
        assert "strategic_playbook.md" in slots
        assert "persuasion_framer.md" in slots
        assert "discourse_policy.py" in slots
        assert "likelihood_modulator.py" in slots
        assert report.issue_count == 1
        assert report.contradiction_count == 1
        assert len(report.cases) >= 4
    finally:
        world.close()


def test_critic_filters_internal_inference_edges_and_group_entity_markers() -> None:
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        timeline.commit_step(
            1,
            delta=StepDelta(
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="edge",
                        target_key="a:stance->b",
                        source="inference",
                        believed_payload={"stance": "hostile"},
                        is_deceptive=True,
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="entity",
                        target_key="group:a|b",
                        source="inference",
                        believed_payload={"group_members": ["a", "b"]},
                    ),
                ],
            ),
        )
        report = EpistemicCritic().critique_episode(world, focal_id="a")
        assert report.metadata["raw_turning_point_count"] >= 2
        assert report.turning_point_count == 0
        assert not any(
            case.category == "deception_started" for case in report.cases
        )
        assert not any(
            "a:stance->b" in case.summary or "group:a|b" in case.summary
            for case in report.cases
        )
    finally:
        world.close()


def test_critic_filters_group_dispatches_and_dealer_grants_but_keeps_authored_secrets() -> None:
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        timeline.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="bilateral_press_a_b_s1",
                        predicate="group_speech",
                        summary="[Private a -> b] DMZ offer.",
                        participants={"a": "actor"},
                        witnesses=["a", "b"],
                    ),
                    EpisodeInput(
                        episode_id="secret_code_t0_s1",
                        predicate="secret_code",
                        summary="Round 1 secret code from the dealer.",
                    ),
                    EpisodeInput(
                        episode_id="secret_dealer_flagged",
                        predicate="event",
                        summary="A flagged dealer grant.",
                        participants={"a": "actor"},
                        witnesses=["a"],
                    ),
                    EpisodeInput(
                        episode_id="authored_secret",
                        predicate="secret",
                        summary="a privately confided a plan.",
                        participants={"a": "actor"},
                        witnesses=["a"],
                    ),
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="group",
                        group_members=["a", "b"],
                        target_type="episode",
                        target_key="bilateral_press_a_b_s1",
                        source="testimony",
                        believed_payload={
                            "summary": "[Private a -> b] DMZ offer.",
                            "group_members": ["a", "b"],
                        },
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="episode",
                        target_key="secret_code_t0_s1",
                        source="perception",
                        believed_payload={"summary": "Round 1 secret code from the dealer."},
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="episode",
                        target_key="secret_dealer_flagged",
                        source="perception",
                        believed_payload={
                            "summary": "A flagged dealer grant.",
                            "dealer_grant": True,
                        },
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["a"],
                        target_type="episode",
                        target_key="authored_secret",
                        source="perception",
                        believed_payload={"summary": "a privately confided a plan."},
                    ),
                ],
            ),
        )
        timeline.commit_step(
            2,
            delta=StepDelta(
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="public",
                        target_type="episode",
                        target_key="authored_secret",
                        source="testimony",
                        believed_payload={"summary": "a privately confided a plan."},
                    )
                ]
            ),
        )
        report = EpistemicCritic().critique_episode(world, focal_id="a")
        assert report.metadata["raw_turning_point_count"] >= 4
        assert report.turning_point_count == 2
        kept = {(case.category, case.step): case.summary for case in report.cases}
        assert ("gap_opened", 1) in kept
        assert "authored_secret" in kept[("gap_opened", 1)]
        assert ("cover_exposure", 2) in kept
        assert "authored_secret" in kept[("cover_exposure", 2)]
        for target in (
            "bilateral_press_a_b_s1",
            "secret_code_t0_s1",
            "secret_dealer_flagged",
        ):
            assert not any(target in case.summary for case in report.cases)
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
                        "likelihood_modulator.py": (
                            "import os\n"
                            "def modulate_observation(payload):\n"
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
                target_slot="likelihood_modulator.py",
                category="calibration",
                summary="Recalibrate the posterior weights.",
            ),
        ),
        target_slots=("likelihood_modulator.py",),
        generation=1,
    )
    # Unsafe LLM code must be discarded; P0 prohibits comment-only '# Reflection' no-ops.
    if updates:
        code = updates["likelihood_modulator.py"]
        assert SandboxValidator().validate(
            code, required_functions=("modulate_observation",)
        ).ok
        assert "import os" not in code
        assert "# Reflection" not in code
    assert archive.list_pareto_elites()


def test_proposer_prompt_includes_architecture_contracts_domain_brief_and_max_tokens(
    tmp_path: Path,
) -> None:
    from contextlib import contextmanager

    archive = TraceArchive(tmp_path / "archive")
    captured: dict[str, object] = {}

    class CapturingClient:
        @contextmanager
        def stage(self, _name: str):
            yield self

        def call_json_api(self, prompt: str, **kwargs):
            captured["prompt"] = prompt
            captured["kwargs"] = kwargs
            return (
                json.dumps(
                    {
                        "likelihood_modulator.py": (
                            "def modulate_observation(payload):\n"
                            "    return {'evidence_sharpness': 1.5, 'strategic_bias': 1.2}\n"
                        )
                    }
                ),
                None,
            )

    proposer = MetaHarnessProposer(
        CapturingClient(),
        archive=archive,
        domain_brief="Sample domain brief with context keys.",
        max_tokens=6144,
    )
    updates = proposer.propose(
        genome=GEN0_GENOME,
        cases=(
            ReflectiveCase(
                case_id="other_slot_loss",
                target_slot="strategic_playbook.md",
                category="good_match_loss",
                summary="Lost match due to approving tainted team.",
                severity=0.88,
                evidence=("roles: p0=Merlin, p1=Assassin",),
            ),
        ),
        target_slots=("likelihood_modulator.py",),
        generation=2,
    )
    assert "likelihood_modulator.py" in updates
    prompt = str(captured["prompt"])
    assert "HARNESS ARCHITECTURE:" in prompt
    assert "ENVIRONMENT & OBJECTIVE BRIEF:" in prompt
    assert "Sample domain brief with context keys." in prompt
    assert "--- contract for likelihood_modulator.py ---" in prompt
    assert "evidence_sharpness" in prompt and "strategic_bias" in prompt
    assert "Lost match due to approving tainted team." in prompt
    assert dict(captured["kwargs"])["max_tokens"] == 6144

    proposer.mark_rejected(GEN0_GENOME, updates, ("likelihood_modulator.py",))
    assert archive.rejected_signatures()
