from __future__ import annotations

import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from canonarc import StepDelta, World
from canonarc.models import EpisodeInput

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.rung0_gate import Rung0BehavioralGate, canonical_genome_hash
from counterarc.archive.store import CandidateArchiveRef, TraceArchive
from counterarc.core.genome import ReflectiveCase
from counterarc.core.llm import LLMClient
from counterarc.core.sandbox import (
    SandboxValidator,
    extract_slot_params,
)
from counterarc.league.metagame import MetaGameLeague
from counterarc.optimizers.local_pareto import (
    _objective_vector,
    pareto_front,
)
from counterarc.optimizers.offline_ope import (
    OfflineTraceEvaluator,
)
from counterarc.optimizers.protocol import CandidateRecord
from counterarc.runtime.schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GEN0_GENOME,
)
from counterarc.suite.evaluator import MatchEvaluator
from counterarc.suite.registry import PluginRegistry


def test_proposer_offline_fallback_perturbs_params_within_bounds() -> None:
    proposer = MetaHarnessProposer(client=LLMClient("stub"), schema=DEFAULT_COGNITIVE_SCHEMA)
    cases = [
        ReflectiveCase(
            case_id="c1",
            target_slot="likelihood_modulator.py",
            category="cal",
            summary="test",
        )
    ]
    proposals = proposer.propose(
        GEN0_GENOME,
        cases=cases,
        target_slots=("likelihood_modulator.py", "leaf_evaluator.py"),
        generation=1,
    ).updates
    assert set(proposals) == {"likelihood_modulator.py", "leaf_evaluator.py"}
    for slot, src in proposals.items():
        old_p = extract_slot_params(GEN0_GENOME.slot(slot))
        new_p = extract_slot_params(src)
        assert old_p is not None and new_p is not None
        assert new_p[0] != old_p[0]
        for key, val in new_p[0].items():
            lo, hi = new_p[1][key]
            assert lo <= val <= hi
        assert SandboxValidator().validate_runtime(DEFAULT_COGNITIVE_SCHEMA.slot(slot), src).ok

def test_missing_objective_imputes_neg_inf(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    g1 = GEN0_GENOME.with_slots({}, genome_id="g1")
    g2 = GEN0_GENOME.with_slots({}, genome_id="g2")
    archive.write_candidate(g1, generation=0, index=0, objectives={"a": 0.9, "b": 0.8}, primary_score=0.85)
    # Missing objective "b" must NOT be imputed as primary_score=0.95!
    archive.write_candidate(g2, generation=0, index=1, objectives={"a": 0.95}, primary_score=0.95)
    elites = archive.list_pareto_elites(objectives=("a", "b"))
    elite_ids = {row["genome_id"] for row in elites}
    assert "g1" in elite_ids

    r1 = CandidateRecord(
        candidate_id="c1", genome=g1, objective_scores={"a": 0.9, "b": 0.8}, score=0.85
    )
    r2 = CandidateRecord(
        candidate_id="c2", genome=g2, objective_scores={"a": 0.95}, score=0.95
    )
    assert _objective_vector(r2, ("a", "b")) == (0.95, float("-inf"))
    front_ids = {r.candidate_id for r in pareto_front([r1, r2])}
    assert "c1" in front_ids

def test_bug1_payload_bank_schema_and_rung0_reload(tmp_path: Path) -> None:
    package = PluginRegistry().get("avalon")
    presets = package.default_presets(2, 0)
    archive = TraceArchive(tmp_path)
    suite = MatchEvaluator(
        package,
        client=LLMClient(provider="stub"),
        archive=archive,
        seed=0,
    )
    batch = suite.evaluate_batch(GEN0_GENOME, presets)
    assert batch.scenarios

    bank = archive.read_payload_bank()
    assert bank.get("leaf_evaluator.py"), "expected harvested leaf payloads"
    assert bank.get("frontier_policy.py"), "expected harvested frontier payloads"
    assert bank.get("likelihood_modulator.py"), "expected harvested likelihood payloads"

    # Every harvested frontier action must carry signal_lower & continuation_lower.
    for rec in bank["frontier_policy.py"]:
        for act in rec["payload"]["actions"]:
            assert "signal_lower" in act
            assert "continuation_lower" in act

    # OfflineTraceEvaluator must cleanly replay GEN0_GENOME on real harvested payloads.
    ope = OfflineTraceEvaluator.from_payload_bank(bank, schema=DEFAULT_COGNITIVE_SCHEMA)
    score = ope.evaluate(GEN0_GENOME)
    assert score.valid, f"OPE failed on real payload bank: {score.error}"
    assert score.frontier_records_replayed >= 1
    assert score.leaf_records_replayed >= 1

    # Rung0BehavioralGate must unwrap OPE dicts without KeyError.
    gate = Rung0BehavioralGate(schema=DEFAULT_COGNITIVE_SCHEMA, payload_bank=bank)
    mutated_slots = {
        "leaf_evaluator.py": GEN0_GENOME.slots["leaf_evaluator.py"].replace(
            '"conf_base": 0.35', '"conf_base": 0.60'
        )
    }
    mutated = GEN0_GENOME.with_slots(mutated_slots, genome_id="mut-leaf")
    result = gate.check(GEN0_GENOME, mutated)
    assert result.passed, f"Rung0 failed on wrapped payload bank: {result.reason}"

    # Proposer created before harvesting must dynamically reload the bank after Gen 0.
    fresh_archive = TraceArchive(tmp_path / "fresh")
    proposer = MetaHarnessProposer(schema=DEFAULT_COGNITIVE_SCHEMA)
    assert proposer.effective_rung0_gate(fresh_archive).payload_bank == {}
    fresh_archive.write_payload_bank(bank)
    proposer.propose(
        genome=GEN0_GENOME,
        cases=(),
        target_slots=("leaf_evaluator.py",),
        generation=1,
        archive=fresh_archive,
    )
    assert proposer.effective_rung0_gate(fresh_archive).payload_bank.get(
        "leaf_evaluator.py"
    )

def test_rung0_gate_rejects_noop_inert_and_crashing_mutants(tmp_path: Path) -> None:
    comment_only = GEN0_GENOME.with_slots(
        {
            "likelihood_modulator.py": (
                GEN0_GENOME.slots["likelihood_modulator.py"]
                + "\n# Reflection 99: pure comment no-op\n"
            )
        },
        genome_id="comment_only",
    )
    assert canonical_genome_hash(comment_only) == canonical_genome_hash(GEN0_GENOME)

    gate = Rung0BehavioralGate(schema=DEFAULT_COGNITIVE_SCHEMA)
    assert gate.check(GEN0_GENOME, comment_only).passed is False

    dead_branch = GEN0_GENOME.with_slots(
        {
            "likelihood_modulator.py": (
                GEN0_GENOME.slots["likelihood_modulator.py"]
                + "\ndef _unused_helper():\n    return 42\n"
            )
        },
        genome_id="dead_branch",
    )
    inert = gate.check(GEN0_GENOME, dead_branch)
    assert inert.passed is False
    assert "likelihood_modulator.py" in inert.inert_slots

    crashing = GEN0_GENOME.with_slots(
        {
            "likelihood_modulator.py": (
                "def modulate_observation(payload):\n    raise ValueError('bad mutant')\n"
            )
        },
        genome_id="crashing",
    )
    crash_res = gate.check(GEN0_GENOME, crashing)
    assert crash_res.passed is False
    assert "likelihood_modulator.py" in crash_res.inert_slots

    archive = TraceArchive(tmp_path)
    archive.write_payload_bank({"likelihood_modulator.py": [{"a": 1}]})
    assert archive.read_payload_bank() == {"likelihood_modulator.py": [{"a": 1}]}

def test_archive_deb_feasible_elites_seen_hashes_export_and_thread_safety(
    tmp_path: Path,
) -> None:
    archive = TraceArchive(tmp_path)
    g_feasible = GEN0_GENOME
    g_infeasible = GEN0_GENOME.with_slots(
        {
            "strategic_playbook.md": (
                GEN0_GENOME.slots["strategic_playbook.md"] + "\n# inf"
            )
        },
        genome_id="infeasible-cand",
    )

    world = World(":memory:")
    try:
        world.timeline("main").commit_step(1, delta=StepDelta())
        ref_f = archive.write_candidate(
            g_feasible,
            generation=0,
            index=0,
            objectives={"win": 0.60},
            primary_score=0.60,
            worlds={"ep_main": (world, "main")},
            metadata={"feasible": True, "feasibility": {"total_violation": 0.0}},
        )
        ref_inf = archive.write_candidate(
            g_infeasible,
            generation=1,
            index=1,
            objectives={"win": 0.99},
            primary_score=0.99,
            metadata={"feasible": False, "feasibility": {"total_violation": 1.0}},
        )
    finally:
        world.close()

    assert isinstance(ref_f, CandidateArchiveRef)
    assert ref_f.model_dump()["genome_hash"] == g_feasible.genome_hash
    # Public timeline.export_snapshot created the sqlite snapshot.
    exported = list((ref_f.directory / "worlds").glob("*.sqlite"))
    assert len(exported) == 1

    # Deb feasibility: infeasible 0.99 row must NOT dominate feasible 0.60 elite!
    elites = archive.list_pareto_elites(limit=5)
    assert len(elites) == 1
    assert elites[0]["candidate_id"] == ref_f.candidate_id
    assert ref_inf.candidate_id not in {e["candidate_id"] for e in elites}

    # In-memory hash indexes.
    hashes = archive.seen_hashes()
    assert g_feasible.genome_hash in hashes
    assert g_infeasible.genome_hash in hashes
    assert archive.find_candidate_for_genome(g_feasible.genome_id) == ref_f.candidate_id

    # Concurrent writes + reads must be thread-safe.
    def _worker(idx: int) -> str:
        g = GEN0_GENOME.with_slots(
            {"strategic_playbook.md": f"thread variant {idx}"},
            genome_id=f"thread-cand-{idx}",
        )
        ref = archive.write_candidate(
            g,
            generation=2,
            index=10 + idx,
            objectives={"win": 0.5 + 0.01 * idx},
            primary_score=0.5 + 0.01 * idx,
            metadata={"feasible": True},
        )
        _ = archive.ledger()
        _ = archive.seen_hashes()
        return ref.candidate_id

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(_worker, range(8)))
    assert len(set(ids)) == 8
    assert len(archive.ledger()) == 10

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

def test_proposer_discards_unsafe_llm_code_and_uses_archive_context(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    archive.write_candidate(
        GEN0_GENOME,
        generation=0,
        index=0,
        objectives={"good": 0.5},
    )

    class BadClient:
        @contextmanager
        def stage(self, name: str) -> Iterator[BadClient]:
            _ = name
            yield self

        def call_json_api(self, prompt: str, **kwargs: Any) -> tuple[str, None]:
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

    proposer = MetaHarnessProposer(BadClient(), schema=DEFAULT_COGNITIVE_SCHEMA)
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
        archive=archive,
    ).updates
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
    archive = TraceArchive(tmp_path / "archive")
    captured_prompt = ""
    captured_kwargs: dict[str, Any] = {}

    class CapturingClient:
        @contextmanager
        def stage(self, _name: str) -> Iterator[CapturingClient]:
            yield self

        def call_json_api(self, prompt: str, **kwargs: Any) -> tuple[str, None]:
            nonlocal captured_prompt
            captured_prompt = prompt
            captured_kwargs.clear()
            captured_kwargs.update(kwargs)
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
        schema=DEFAULT_COGNITIVE_SCHEMA,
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
        archive=archive,
    ).updates
    assert "likelihood_modulator.py" in updates
    prompt = captured_prompt
    assert "HARNESS ARCHITECTURE:" in prompt
    assert "ENVIRONMENT & OBJECTIVE BRIEF:" in prompt
    assert "Sample domain brief with context keys." in prompt
    assert "--- contract for likelihood_modulator.py ---" in prompt
    assert "evidence_sharpness" in prompt and "strategic_bias" in prompt
    assert "Lost match due to approving tainted team." in prompt
    assert captured_kwargs["max_tokens"] == 6144

    proposer.mark_rejected(
        GEN0_GENOME, updates, ("likelihood_modulator.py",), archive=archive
    )
    assert archive.rejected_signatures()


def test_rung0_gate_backfills_legacy_partial_payload_bank() -> None:
    """Legacy partial banked payloads never raise KeyError on direct-indexing slots."""
    legacy_bank = {
        "leaf_evaluator.py": [
            {
                "payload": {
                    "value": 0.8,
                    "confidence": 0.9,
                    "support": 1.0,
                    "support_weight": 1.0,
                    "risk": 0.1,
                    "domain_features": {},
                },
                "realized_utility": 1.0,
            }
        ],
        "frontier_policy.py": [
            {
                "payload": {
                    "actions": [
                        {
                            "action_id": "act_a",
                            "unconditional_signal": -0.3,
                            "continuation_value": 0.7,
                            "expected_risk": 0.1,
                            "terminal_transition": False,
                        }
                    ],
                    "focal_entropy": 0.6,
                    "public_entropy": 0.8,
                },
                "chosen_action_id": "act_a",
                "best_action_id": "act_a",
                "realized_utility": 1.0,
            }
        ],
        "likelihood_modulator.py": [
            {
                "payload": {
                    "action": "approve",
                    "actor_id": "p1",
                    "observer_id": "p0",
                    "space_kind": "focal",
                    "is_self_actor": False,
                    "choice_count": 2,
                    "actor_action_count": 1,
                    "actor_total_actions": 2,
                    "actor_action_share": 0.5,
                    "is_novel_for_actor": False,
                    "table_action_count": 1,
                    "table_action_share": 0.5,
                    "likelihood_spread": 0.4,
                    "likelihood_tv_from_uniform": 0.2,
                    "labels": ["a", "b"],
                    "label_likelihoods": {"a": 0.7, "b": 0.3},
                    "actor_prior": {"a": 0.5, "b": 0.5},
                    "actor_reliability": 0.4,
                    "table_reliability": 0.4,
                    "is_repeat_actor": False,
                    "is_repeat_table": False,
                    "table_surprise": 0.2,
                    "consensus_excess": 0.0,
                    "choice_freedom": 0.25,
                    "space_entropy": 0.7,
                    "is_actor_pinned": False,
                    "actor_breach_count": 0,
                    "actor_breach_rate": 0.0,
                    "broke_recent_commitment": False,
                    "domain_context": {},
                }
            }
        ],
    }

    strict_candidate = GEN0_GENOME.with_slots(
        {
            "leaf_evaluator.py": (
                "def score_nonterminal_leaf(payload):\n"
                "    _ = (payload['outcome'], payload['action_id'], payload['focal_id'])\n"
                "    return payload['value'] + 0.1 * payload['branch_probability'] + payload['expected_info_gain']\n"
            ),
            "frontier_policy.py": (
                "def appraise_frontier(payload):\n"
                "    _ = payload['focal_id']\n"
                "    scores = {}\n"
                "    for a in payload['actions']:\n"
                "        scores[a['action_id']] = (\n"
                "            a['total_value'] + 0.05 * a['safety_value']\n"
                "            - 0.05 * a['credal_width'] + 0.1 * a['expected_info_gain']\n"
                "            + 0.01 * a['expected_confidence']\n"
                "        )\n"
                "    return {\n"
                "        'credal_conservatism': 0.5,\n"
                "        'dominance_epsilon': 0.0,\n"
                "        'pareto_axes': ['signal', 'continuation', 'safety'],\n"
                "        'terminal_safety_penalty': 1.0,\n"
                "        'protect_top_priority': False,\n"
                "        'priority_scores': scores,\n"
                "        'soft_veto_ids': [],\n"
                "    }\n"
            ),
            "likelihood_modulator.py": (
                "def modulate_observation(payload):\n"
                "    s = clamp(\n"
                "        1.1 + payload['prior_surprise'] + 0.1 * payload['expected_action_likelihood']\n"
                "        + 0.05 * payload['prior_plausibility'] + 0.05 * payload['actor_frequency_excess'],\n"
                "        0.25,\n"
                "        4.0,\n"
                "    )\n"
                "    return {'evidence_sharpness': s, 'strategic_bias': 1.0, 'noise_blend': 0.0}\n"
            ),
        },
        genome_id="strict-direct-indexing",
    )

    gate = Rung0BehavioralGate(schema=DEFAULT_COGNITIVE_SCHEMA, payload_bank=legacy_bank)
    res = gate.check(GEN0_GENOME, strict_candidate)
    assert res.passed, res.reason
    assert res.inert_slots == ()
