"""Regression tests for the 6 live integration bugs caught in the audit."""

from __future__ import annotations

from pathlib import Path

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.rung0_gate import Rung0BehavioralGate
from counterarc.archive.store import TraceArchive
from counterarc.cli import build_parser
from counterarc.core.epistemic_ir import (
    ActionLikelihoodOp,
    CommitmentEffectSpec,
    ObservationEvent,
)
from counterarc.core.genome_schema import GEN0_GENOME
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match
from counterarc.critic.postmortem import EpistemicCritic
from counterarc.optimizers.local_pareto import LocalParetoBackend
from counterarc.optimizers.offline_ope import OfflineTraceEvaluator
from counterarc.optimizers.params_tuner import ParamsTuner
from counterarc.optimizers.protocol import OptimizationConfig
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.memory import WorldMemoryAdapter
from counterarc.suite.executor import ParallelMatchExecutor
from counterarc.suite.harness import BenchmarkSuite
from counterarc.suite.registry import PluginRegistry


# ---------------------------------------------------------------------------
# Bug 1: payload_bank.json wrapper mismatch + missing frontier_candidate keys
# ---------------------------------------------------------------------------
def test_bug1_payload_bank_schema_and_rung0_reload(tmp_path: Path) -> None:
    package = PluginRegistry().get("avalon")
    presets = package.default_presets(2, 0)
    archive = TraceArchive(tmp_path)
    suite = BenchmarkSuite(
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
    ope = OfflineTraceEvaluator.from_payload_bank(bank)
    score = ope.evaluate(GEN0_GENOME)
    assert score.valid, f"OPE failed on real payload bank: {score.error}"
    assert score.frontier_records_replayed >= 1
    assert score.leaf_records_replayed >= 1

    # Rung0BehavioralGate must unwrap OPE dicts without KeyError.
    gate = Rung0BehavioralGate(payload_bank=bank)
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
    proposer = MetaHarnessProposer(archive=fresh_archive)
    assert proposer.rung0_gate.payload_bank == {}
    fresh_archive.write_payload_bank(bank)
    proposer.propose(
        genome=GEN0_GENOME,
        cases=(),
        target_slots=("leaf_evaluator.py",),
        generation=1,
    )
    assert proposer.rung0_gate.payload_bank.get("leaf_evaluator.py")


# ---------------------------------------------------------------------------
# Bug 2: PlanningResult.all_candidates keeps pruned actions in live traces
# ---------------------------------------------------------------------------
def test_bug2_live_match_preserves_all_candidates_in_trace() -> None:
    package = PluginRegistry().get("avalon")
    preset = package.default_presets(1, 0)[0]
    env = package.env_factory(preset, 0)
    agents = {
        seat: CounterArcAgent(
            seat,
            genome=GEN0_GENOME,
            client=LLMClient(provider="stub"),
            seat_ids=env.participants(),
        )
        for seat in env.participants()
    }
    record = drive_match(env, agents)
    saw_pruned_in_summaries = False
    for trace in record.cognitive_traces.values():
        for turn in trace.planner_turns:
            summary_ids = {s["action_id"] for s in turn.candidate_summaries}
            # Every surviving, dominated, and catastrophic id must be present in summaries.
            pruned_ids = set(turn.dominated_ids) | set(turn.catastrophic_ids)
            if pruned_ids:
                assert pruned_ids.issubset(summary_ids)
                saw_pruned_in_summaries = True
            # Selected action summary must be present whenever summaries are non-empty.
            if turn.candidate_summaries and turn.selected_action_id:
                assert turn.selected_action_id in summary_ids
            # Frontier candidate keys must exist on real traces.
            for s in turn.candidate_summaries:
                assert "signal_lower" in s
                assert "continuation_lower" in s
    assert saw_pruned_in_summaries, "expected at least one turn with pruned actions in Avalon"


# ---------------------------------------------------------------------------
# Bug 3: ground_truth_labels captured on MatchRecord and scored under w*
# ---------------------------------------------------------------------------
def test_bug3_match_record_and_critic_use_ground_truth_labels() -> None:
    package = PluginRegistry().get("avalon")
    preset = package.default_presets(1, 0)[0]
    env = package.env_factory(preset, 0)
    agents = {
        seat: CounterArcAgent(
            seat,
            genome=GEN0_GENOME,
            client=LLMClient(provider="stub"),
            seat_ids=env.participants(),
        )
        for seat in env.participants()
    }
    record = drive_match(env, agents)
    assert record.ground_truth_labels
    assert set(record.ground_truth_labels.keys()) == set(env.participants())

    # Omniscient w* scoring over subset_threshold belief_eval_specs.
    truth = {"p0": "servant", "p1": "minion", "p2": "servant"}
    bad_summary = {
        "action_id": "team_tainted",
        "total_value": 0.6,
        "continuation_value": 0.5,
        "expected_risk": 0.1,
        "belief_eval_specs": [
            {
                "kind": "subset_threshold",
                "weight": 1.0,
                "entities": ["p0", "p1"],
                "target_labels": ["minion"],
                "threshold_count": 1,
                "activation_rate": 1.0,
                "below_threshold_value": 1.0,
                "above_threshold_value": 0.0,
            }
        ],
    }
    good_summary = {
        "action_id": "team_clean",
        "total_value": 0.4,
        "continuation_value": 0.4,
        "expected_risk": 0.1,
        "belief_eval_specs": [
            {
                "kind": "subset_threshold",
                "weight": 1.0,
                "entities": ["p0", "p2"],
                "target_labels": ["minion"],
                "threshold_count": 1,
                "activation_rate": 1.0,
                "below_threshold_value": 1.0,
                "above_threshold_value": 0.0,
            }
        ],
    }
    s_bad = EpistemicCritic._hindsight_score_candidate(
        bad_summary, lost=True, ground_truth_labels=truth, selected_action_id="team_tainted"
    )
    s_good = EpistemicCritic._hindsight_score_candidate(
        good_summary, lost=True, ground_truth_labels=truth, selected_action_id="team_tainted"
    )
    assert s_good > s_bad
    assert s_good == 1.0
    assert s_bad == 0.0


# ---------------------------------------------------------------------------
# Bug 4: OfflineTraceEvaluator frontier gradient + active_slots + CLI/LocalPareto wiring
# ---------------------------------------------------------------------------
def test_bug4_frontier_ope_gradient_active_slots_and_params_tuner_wiring(tmp_path: Path) -> None:
    package = PluginRegistry().get("avalon")
    presets = package.default_presets(2, 0)
    archive = TraceArchive(tmp_path)
    suite = BenchmarkSuite(package, client=LLMClient(provider="stub"), archive=archive, seed=0)
    suite.evaluate_batch(GEN0_GENOME, presets)
    bank = archive.read_payload_bank()

    # Check active_slots excludes discourse_policy.py (zero OPE records).
    ope = OfflineTraceEvaluator.from_payload_bank(bank)
    active = ope.active_slots()
    assert "discourse_policy.py" not in active
    assert "frontier_policy.py" in active

    # Synthetic frontier record with credal spread where pessimism changes priority ranking.
    frontier_only = OfflineTraceEvaluator.from_payload_bank(
        {
            "frontier_policy.py": [
                {
                    "payload": {
                        "actions": [
                            {
                                "action_id": "safe",
                                "unconditional_signal": 0.0,
                                "signal_lower": 0.0,
                                "signal_upper": 0.0,
                                "continuation_value": 0.6,
                                "continuation_lower": 0.55,
                                "continuation_upper": 0.65,
                                "expected_risk": 0.05,
                                "terminal_transition": False,
                            },
                            {
                                "action_id": "risky",
                                "unconditional_signal": 0.0,
                                "signal_lower": -0.9,
                                "signal_upper": 0.0,
                                "continuation_value": 0.7,
                                "continuation_lower": 0.0,
                                "continuation_upper": 0.8,
                                "expected_risk": 0.4,
                                "terminal_transition": False,
                            },
                        ],
                        "focal_entropy": 1.0,
                        "public_entropy": 1.0,
                    },
                    "chosen_action_id": "safe",
                    "best_action_id": "safe",
                    "realized_utility": 1.0,
                }
            ]
        }
    )
    optimistic = GEN0_GENOME.with_slots(
        {
            "frontier_policy.py": GEN0_GENOME.slots["frontier_policy.py"].replace(
                '"pessimism_scale": 0.25', '"pessimism_scale": 0.0'
            )
        },
        genome_id="opt",
    )
    pessimistic = GEN0_GENOME.with_slots(
        {
            "frontier_policy.py": GEN0_GENOME.slots["frontier_policy.py"].replace(
                '"pessimism_scale": 0.25', '"pessimism_scale": 1.0'
            )
        },
        genome_id="pess",
    )
    s_opt = frontier_only.evaluate(optimistic)
    s_pess = frontier_only.evaluate(pessimistic)
    assert s_pess.q_ranking_score > s_opt.q_ranking_score

    # ParamsTuner skips inactive discourse_policy.py slot cleanly.
    tuner = ParamsTuner(seed=7)
    res = tuner.tune(
        GEN0_GENOME,
        frontier_only,
        target_slots=("discourse_policy.py", "frontier_policy.py"),
        lhs_samples=4,
        cma_generations=1,
        top_k=2,
    )
    assert {c.slot for c in res.coordinates} == {"frontier_policy.py"}

    # CLI exposes --tune-params and --actor-concurrency.
    parser = build_parser()
    parsed = parser.parse_args(
        ["evolve", "--env", "avalon", "--tune-params", "--actor-concurrency", "4"]
    )
    assert parsed.tune_params is True
    assert parsed.actor_concurrency == 4

    # LocalParetoBackend can invoke ParamsTuner inner screen via params_tuner_fn.
    proposer = MetaHarnessProposer(archive=archive)

    def _params_tuner_fn(parent_genome, slots, generation):
        local_ope = OfflineTraceEvaluator.from_payload_bank(archive.read_payload_bank())
        active_ope = local_ope.active_slots()
        tuned_slots = tuple(s for s in slots if s in active_ope)
        if not tuned_slots:
            return None
        local_tuner = ParamsTuner(seed=1 + generation)
        tuning = local_tuner.tune(
            parent_genome,
            local_ope,
            target_slots=tuned_slots,
            lhs_samples=6,
            cma_generations=2,
            top_k=3,
        )
        for elite in tuning.elites:
            if elite.genome.content_hash() != parent_genome.content_hash():
                return elite.genome
        return None

    backend = LocalParetoBackend(
        proposer,
        archive=archive,
        params_tuner_fn=_params_tuner_fn,
        seed=1,
    )
    opt_res = backend.optimize(
        GEN0_GENOME,
        lambda g, sc: suite.evaluate_batch(g, sc),
        config=OptimizationConfig(
            generations=1,
            scenarios=tuple(presets),
            target_slots=("leaf_evaluator.py", "frontier_policy.py"),
        ),
    )
    assert len(opt_res.history) == 2


# ---------------------------------------------------------------------------
# Bug 5: Explicit actor_concurrency overrides deal-divisor budget
# ---------------------------------------------------------------------------
def test_bug5_actor_concurrency_budget() -> None:
    default_exec = ParallelMatchExecutor(concurrency=4)
    assert default_exec.per_match_actor_budget(4) == 1

    explicit_exec = ParallelMatchExecutor(concurrency=1, actor_concurrency=4)
    assert explicit_exec.per_match_actor_budget(1) == 4
    assert explicit_exec.per_match_actor_budget(20) == 4

    package = PluginRegistry().get("avalon")
    suite = BenchmarkSuite(package, client=LLMClient(provider="stub"), concurrency=1, actor_concurrency=3)
    assert suite.actor_concurrency == 3


# ---------------------------------------------------------------------------
# Bug 6: facade_reversal retires old promise + restore() preserves child branches
# ---------------------------------------------------------------------------
def test_bug6_facade_reversal_retires_prior_and_restore_preserves_branches() -> None:
    mem = WorldMemoryAdapter("alice", seat_ids=("alice", "bob", "dave"))
    # Bilateral promise at step 1 by bob toward dave.
    mem.ingest_event(
        ObservationEvent(
            event_id="dm_1",
            step=1,
            kind="group_speech",
            actor_id="bob",
            summary="I will support dave.",
            scope="group",
            group_members=("alice", "bob"),
            channel_id="dm_alice_bob",
            utterance_text="I will support dave.",
        )
    )
    assert len(mem.active_commitments(actor_id="bob")) == 1

    # Summit reversal at step 2 retires the contradicted bilateral promise.
    rev1 = mem.ingest_event(
        ObservationEvent(
            event_id="summit_2",
            step=2,
            kind="public_speech",
            actor_id="bob",
            summary="I will oppose dave.",
            scope="public",
            channel_id="summit",
            utterance_text="I will oppose dave.",
        )
    )
    assert any(r.kind == "facade_reversal" and r.actor_id == "bob" for r in rev1)

    # A second summit turn repeating the opposition must NOT emit a duplicate reversal.
    rev2 = mem.ingest_event(
        ObservationEvent(
            event_id="summit_3",
            step=3,
            kind="public_speech",
            actor_id="bob",
            summary="I will oppose dave.",
            scope="public",
            channel_id="summit",
            utterance_text="I will oppose dave.",
        )
    )
    assert not any(r.kind == "facade_reversal" for r in rev2)

    # A subsequent action denying dave must NOT breach the already-retired bilateral promise.
    breaches = mem.ingest_event(
        ObservationEvent(
            event_id="act_4",
            step=4,
            kind="action",
            actor_id="bob",
            summary="bob rejected dave",
            scope="public",
            epistemic_ops=(
                ActionLikelihoodOp(
                    actor_id="bob",
                    action="reject_dave",
                    legal_actions=("support_dave", "reject_dave"),
                    commitment_effects=(
                        CommitmentEffectSpec(
                            predicate="support",
                            polarity="deny",
                            target_ids=("dave",),
                        ),
                    ),
                ),
            ),
        )
    )
    assert not any(b.kind == "commitment_breach" for b in breaches)

    # Snapshot before advancing, fork a child branch past snap.head_step, then restore().
    snap = mem.snapshot()
    mem.ingest_event(
        ObservationEvent(
            event_id="summit_5",
            step=5,
            kind="public_speech",
            actor_id="bob",
            summary="I trust dave.",
            scope="public",
            channel_id="summit",
            utterance_text="I trust dave.",
        )
    )
    child = mem.fork()
    child_tl_id = str(child.timeline.timeline_id)
    child_head_before = int(child.timeline.info().head_step)

    mem.restore(snap)
    # Child branch created past snap.head_step must remain intact and queryable!
    assert str(mem.world.timeline(child_tl_id).timeline_id) == child_tl_id
    assert int(mem.world.timeline(child_tl_id).info().head_step) == child_head_before
    assert int(mem.timeline.info().head_step) == int(snap.head_step)
