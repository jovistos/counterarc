"""Stage 3 & Stage 4 invariant, determinism, critic, OPE, and search tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from canonarc.models import CommitmentRecord
from canonarc.store import InMemoryBackend
from canonarc.tom import ConstraintSpace, SubsetCountConstraint

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.cli import main as cli_main
from counterarc.core.channels import SeatOutcome
from counterarc.core.epistemic_ir import (
    ActionLikelihoodOp,
    CommitmentEffectSpec,
    ObservationEvent,
)
from counterarc.core.genome_schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from counterarc.core.llm import LLMClient
from counterarc.core.match import drive_match
from counterarc.core.sandbox import SandboxedSlotRunner, extract_slot_params
from counterarc.critic.postmortem import EpistemicCritic
from counterarc.optimizers.local_pareto import (
    LocalParetoBackend,
    _objective_vector,
    pareto_front,
)
from counterarc.optimizers.offline_ope import OfflineTraceEvaluator
from counterarc.optimizers.params_tuner import ParamsTuner, promote_params_elites
from counterarc.optimizers.protocol import (
    BatchEvalResult,
    CandidateRecord,
    OptimizationConfig,
    ReflectiveCase,
    ScenarioResult,
)
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.belief_tracker import ActionObservation, HeterogeneousBeliefTracker
from counterarc.runtime.memory import WorldMemoryAdapter
from counterarc.runtime.trace import EpisodeCognitiveTrace, PlannerTurnTrace
from counterarc.suite.registry import PluginRegistry


def _make_runner() -> SandboxedSlotRunner:
    return SandboxedSlotRunner(
        GEN0_GENOME.slots,
        expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
    )


# ---------------------------------------------------------------------------
# Stage 3A: Tracker / Memory snapshot, restore, fork, ephemeral, contradictions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("env_name", ["avalon", "decrypto", "leduc", "welfare_diplomacy"])
def test_tracker_snapshot_restore_fork_bitwise_identical_all_plugins(env_name: str) -> None:
    package = PluginRegistry().get(env_name)
    presets = package.default_presets(1, 0)
    env = package.env_factory(presets[0], 0)
    seats = env.participants()
    focal = seats[0]
    seed = env.epistemic_seed(focal)
    assert seed.public_space is not None and seed.focal_space is not None

    tracker = HeterogeneousBeliefTracker(
        seed.public_space,
        seed.focal_space,
        focal_id=focal,
        slot_runner=_make_runner(),
        actor_ids=seats,
        group_spaces=seed.group_spaces,
        group_space_mode="all",
    )
    labels = tuple(seed.public_space.labels)
    if len(labels) >= 2:
        obs = ActionObservation(
            actor_id=seats[1],
            action="act_a",
            legal_actions=("act_a", "act_b"),
            public_label_likelihoods={labels[0]: 0.8, labels[1]: 0.2},
            strategic_label_likelihoods={labels[0]: 0.85, labels[1]: 0.15},
            public=True,
        )
    else:
        obs = ActionObservation(
            actor_id=seats[1],
            action="act_a",
            legal_actions=("act_a", "act_b"),
            public=True,
        )

    # Apply a hard pruning constraint if possible on focal space so pruned indices exist.
    if isinstance(tracker.focal_space, ConstraintSpace) and len(labels) >= 2:
        tracker.apply_constraint(
            SubsetCountConstraint(
                entities=frozenset({seats[0]}),
                target_labels=frozenset(labels[:-1]),
                min_count=1,
                max_count=1,
                reason="prune_test",
            ),
            scope="chain",
            prune_dead_worlds=True,
        )

    snap = tracker.snapshot()
    forked = tracker.fork()
    payload_before = tracker._modulation_payload(
        obs,
        tracker.focal_space,
        space_kind="focal",
        observer_id=focal,
        ledger=tracker._focal_ledger,
    )

    tracker.record_breach(seats[1])
    tracker.observe(obs)
    pub_after_1 = tracker.public_space.log_weights.copy()
    foc_after_1 = tracker.focal_space.log_weights.copy()
    grp_after_1 = {
        gid: space.log_weights.copy() for gid, space in tracker.group_spaces.items()
    }

    tracker.restore(snap)
    payload_restored = tracker._modulation_payload(
        obs,
        tracker.focal_space,
        space_kind="focal",
        observer_id=focal,
        ledger=tracker._focal_ledger,
    )
    assert payload_restored == payload_before

    tracker.record_breach(seats[1])
    tracker.observe(obs)
    assert np.array_equal(tracker.public_space.log_weights, pub_after_1)
    assert np.array_equal(tracker.focal_space.log_weights, foc_after_1)
    for gid, arr in grp_after_1.items():
        assert np.array_equal(tracker.group_spaces[gid].log_weights, arr)

    # Forked clone must be completely isolated from the original.
    forked.record_breach(seats[1])
    forked.observe(obs)
    assert np.array_equal(forked.public_space.log_weights, pub_after_1)
    assert np.array_equal(forked.focal_space.log_weights, foc_after_1)


def test_memory_ephemeral_fork_export_and_contradictions(tmp_path: Path) -> None:
    mem = WorldMemoryAdapter("alice", seat_ids=("alice", "bob", "carol"))
    assert isinstance(mem.world.store, InMemoryBackend)

    # Bilateral promise at step 1 by bob toward carol.
    ev1 = ObservationEvent(
        event_id="ev_dm_1",
        step=1,
        kind="group_speech",
        actor_id="bob",
        summary="I will support carol.",
        scope="group",
        group_members=("alice", "bob"),
        channel_id="dm_alice_bob",
        utterance_text="I will support carol.",
    )
    assert mem.ingest_event(ev1) == ()
    assert len(mem.active_commitments(actor_id="bob")) == 1

    # Fork before summit reversal and check isolation.
    forked = mem.fork()
    snap = mem.snapshot()

    # Action breach of bob's bilateral promise (checked before any intervening
    # summit episode mentioning carol suppresses breach attribution).
    ev_act = ObservationEvent(
        event_id="ev_act_2",
        step=2,
        kind="action",
        actor_id="bob",
        summary="bob rejected carol",
        scope="public",
        epistemic_ops=(
            ActionLikelihoodOp(
                actor_id="bob",
                action="reject_carol",
                legal_actions=("support_carol", "reject_carol"),
                commitment_effects=(
                    CommitmentEffectSpec(
                        predicate="support",
                        polarity="deny",
                        target_ids=("carol",),
                    ),
                ),
            ),
        ),
    )
    breaches = mem.ingest_event(ev_act)
    assert any(b.kind == "commitment_breach" and b.actor_id == "bob" for b in breaches)

    # Bilateral promise toward dave followed by summit reversal (facade_reversal).
    mem.register_entity("dave")
    mem.ingest_event(
        ObservationEvent(
            event_id="ev_dm_3",
            step=3,
            kind="group_speech",
            actor_id="bob",
            summary="I will support dave.",
            scope="group",
            group_members=("alice", "bob"),
            channel_id="dm_alice_bob",
            utterance_text="I will support dave.",
        )
    )
    reversals = mem.ingest_event(
        ObservationEvent(
            event_id="ev_summit_4",
            step=4,
            kind="public_speech",
            actor_id="bob",
            summary="I will oppose dave.",
            scope="public",
            channel_id="summit",
            utterance_text="I will oppose dave.",
        )
    )
    assert any(r.kind == "facade_reversal" and r.actor_id == "bob" for r in reversals)
    assert len(forked.facade_reversals) == 0

    # Export ephemeral world to SQLite via TraceArchive.
    archive = TraceArchive(tmp_path)
    archive.write_candidate(
        GEN0_GENOME,
        generation=0,
        index=0,
        objectives={"score": 0.5},
        worlds={"alice_ep0": (mem.world, "main")},
    )
    sqlite_files = list((archive.candidate_dir("gen_0000_cand_000") / "worlds").glob("*.sqlite"))
    assert len(sqlite_files) == 1 and sqlite_files[0].stat().st_size > 0

    # Restore clears post-snapshot reversals and commitments cleanly.
    mem.restore(snap)
    assert len(mem.facade_reversals) == 0
    assert len(mem.active_commitments(actor_id="bob")) == 1
    assert isinstance(mem.commitments[0], CommitmentRecord)


# ---------------------------------------------------------------------------
# Stage 3B: Pure legal_actions, stage_limit, parallel simultaneous decide()
# ---------------------------------------------------------------------------
def test_decrypto_legal_actions_is_pure() -> None:
    package = PluginRegistry().get("decrypto")
    preset = package.default_presets(1, 0)[0]
    env = package.env_factory(preset, 0)
    # Advance hint transmission to enter simultaneous code_guess stage.
    agents = {
        seat: CounterArcAgent(seat, genome=GEN0_GENOME, seat_ids=env.participants())
        for seat in env.participants()
    }
    for seat in env.participants():
        agents[seat].initialize_epistemics(env.epistemic_seed(seat))
    for seat in env.participants():
        visible = [e for e in env.initial_observations() if e.scope == "public" or seat in e.group_members or seat in e.chain]
        if visible:
            agents[seat].observe(visible)
    hint_stage = env.current_stage()
    assert hint_stage is not None
    legal = env.legal_actions("encoder", hint_stage, belief_view=agents["encoder"].belief_view())
    from counterarc.core.ports import TurnContext

    dec = agents["encoder"].decide(
        hint_stage,
        legal,
        context=TurnContext(step=hint_stage.step, participants=env.participants()),
    )
    env.apply((dec,))
    guess_stage = env.current_stage()
    assert guess_stage is not None and guess_stage.kind == "simultaneous"
    before = dict(env._last_round_posteriors)
    _ = env.legal_actions("decoder", guess_stage, belief_view=agents["decoder"].belief_view())
    _ = env.legal_actions("interceptor", guess_stage, belief_view=agents["interceptor"].belief_view())
    assert env._last_round_posteriors == before


def test_drive_match_stage_limit_returns_clean_outcome() -> None:
    package = PluginRegistry().get("avalon")
    preset = package.default_presets(1, 0)[0]
    env = package.env_factory(preset, 0)
    agents = {
        seat: CounterArcAgent(seat, genome=GEN0_GENOME, seat_ids=env.participants())
        for seat in env.participants()
    }
    record = drive_match(env, agents, max_stages=1)
    assert record.termination_reason == "stage_limit"
    assert record.stage_count == 1


@pytest.mark.parametrize("env_name", ["avalon", "decrypto", "leduc", "welfare_diplomacy"])
def test_parallel_simultaneous_decide_matches_serial_all_plugins(env_name: str) -> None:
    package = PluginRegistry().get(env_name)
    presets = package.default_presets(1, 0)

    def run_once(max_parallel_actors: int) -> dict[str, object]:
        env = package.env_factory(presets[0], 7)
        agents = {
            seat: CounterArcAgent(
                seat,
                genome=GEN0_GENOME,
                client=LLMClient(provider="stub"),
                seat_ids=env.participants(),
            )
            for seat in env.participants()
        }
        rec = drive_match(env, agents, max_parallel_actors=max_parallel_actors)
        slot_errs = {s: a.slot_errors for s, a in agents.items() if a.slot_errors}
        assert not slot_errs, f"slot_errors under max_parallel_actors={max_parallel_actors}: {slot_errs}"
        return {
            "outcomes": {
                seat: (round(o.raw_utility, 8), round(o.normalized_utility, 8), o.wins, o.losses)
                for seat, o in rec.seat_outcomes.items()
            },
            "transcript": rec.transcript,
            "steps": rec.steps_completed,
            "stages": rec.stage_count,
            "reason": rec.termination_reason,
        }

    serial = run_once(1)
    parallel = run_once(4)
    assert parallel == serial


# ---------------------------------------------------------------------------
# Stage 4A: Hindsight counterfactuals, epistemic_diff, missing-obj -inf
# ---------------------------------------------------------------------------
def test_critic_emits_hindsight_counterfactual_cases_and_epistemic_asymmetry() -> None:
    mem = WorldMemoryAdapter("alice", seat_ids=("alice", "bob"))
    mem.ingest_event(
        ObservationEvent(
            event_id="priv_1",
            step=1,
            kind="private_fact",
            actor_id="alice",
            summary="alice holds secret key",
            scope="chain",
            chain=("alice",),
        )
    )
    trace = EpisodeCognitiveTrace(
        seat_id="alice",
        planner_turns=(
            PlannerTurnTrace(
                step=2,
                stage_id="choose_a",
                candidates_total=2,
                dominated_ids=("act_best",),
                surviving_ids=("act_bad",),
                selected_action_id="act_bad",
                selected_risk=0.6,
                selected_continuation=0.1,
                used_llm=False,
                frontier_size=1,
                candidate_summaries=(
                    {
                        "action_id": "act_bad",
                        "total_value": 0.2,
                        "effective_priority": 0.2,
                        "continuation_value": 0.1,
                        "expected_risk": 0.6,
                        "domain_features": {},
                    },
                    {
                        "action_id": "act_best",
                        "total_value": 0.8,
                        "effective_priority": 0.8,
                        "continuation_value": 0.9,
                        "expected_risk": 0.05,
                        "domain_features": {},
                    },
                ),
            ),
        ),
    )
    critic = EpistemicCritic()
    report = critic.critique_episode(
        mem.world,
        focal_id="alice",
        cognitive_trace=trace,
        outcome=SeatOutcome(seat_id="alice", faction_id="f1", role_label="r", normalized_utility=0.0, losses=1),
        ground_truth_labels={"winning_action_id": "act_best"},
    )
    cats = {c.category for c in report.cases}
    assert "hindsight_shield_regret" in cats
    assert "epistemic_asymmetry" in cats
    assert trace.llm_selector_invocation_rate == 0.0
    assert trace.mean_frontier_size == 1.0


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

    r1 = CandidateRecord("c1", g1, {"a": 0.9, "b": 0.8}, score=0.85)
    r2 = CandidateRecord("c2", g2, {"a": 0.95}, score=0.95)
    assert _objective_vector(r2, ("a", "b")) == (0.95, float("-inf"))
    front_ids = {r.candidate_id for r in pareto_front([r1, r2])}
    assert "c1" in front_ids


# ---------------------------------------------------------------------------
# Stage 4B: OfflineTraceEvaluator & ParamsTuner (LHS + Sep-CMA-ES)
# ---------------------------------------------------------------------------
def test_offline_ope_and_params_tuner_promote_elites() -> None:
    bank = {
        "likelihood_modulator.py": [
            {
                "actor_id": "bob",
                "payload": {
                    "action": "vote_a",
                    "actor_id": "bob",
                    "observer_id": "alice",
                    "space_kind": "focal",
                    "is_self_actor": False,
                    "choice_count": 2,
                    "actor_action_count": 0,
                    "actor_total_actions": 1,
                    "actor_action_share": 0.0,
                    "is_novel_for_actor": True,
                    "table_action_count": 0,
                    "table_action_share": 0.0,
                    "likelihood_spread": 0.6,
                    "likelihood_tv_from_uniform": 0.3,
                    "labels": ["l1", "l2"],
                    "label_likelihoods": {"l1": 0.8, "l2": 0.2},
                    "actor_prior": {"l1": 0.5, "l2": 0.5},
                    "actor_reliability": 0.3,
                    "table_reliability": 0.2,
                    "is_repeat_actor": False,
                    "is_repeat_table": False,
                    "table_surprise": 0.25,
                    "consensus_excess": 0.1,
                    "choice_freedom": 0.5,
                    "space_entropy": 0.8,
                    "is_actor_pinned": False,
                    "actor_breach_count": 0,
                    "actor_breach_rate": 0.0,
                    "broke_recent_commitment": False,
                    "domain_context": {},
                },
                "labels": ["l1", "l2"],
                "label_likelihoods": {"l1": 0.8, "l2": 0.2},
                "true_label": "l1",
                "legal_action_count": 2,
                "step": 1,
                "prior_before": {"l1": 0.5, "l2": 0.5},
            }
        ],
        "leaf_evaluator.py": [
            {
                "payload": {
                    "value": 0.9,
                    "confidence": 0.8,
                    "support": 1.0,
                    "support_weight": 1.0,
                    "risk": 0.1,
                    "terminal": False,
                    "domain_features": {},
                },
                "realized_utility": 1.0,
            },
            {
                "payload": {
                    "value": 0.1,
                    "confidence": 0.8,
                    "support": 1.0,
                    "support_weight": 1.0,
                    "risk": 0.8,
                    "terminal": False,
                    "domain_features": {},
                },
                "realized_utility": 0.0,
            },
        ],
        "frontier_policy.py": [
            {
                "payload": {"actions": [], "focal_entropy": 0.5, "public_entropy": 0.5},
                "chosen_action_id": "a1",
                "best_action_id": "a1",
                "realized_utility": 1.0,
            }
        ],
    }
    ope = OfflineTraceEvaluator.from_payload_bank(bank)
    base_score = ope.evaluate(GEN0_GENOME)
    assert base_score.valid
    assert base_score.belief_steps_replayed == 1
    assert base_score.leaf_records_replayed == 2
    assert base_score.frontier_records_replayed == 1
    assert 0.0 <= base_score.brier_score <= 1.0
    assert base_score.q_ranking_score >= 0.5

    tuner = ParamsTuner(seed=42)
    tuned = tuner.tune(
        GEN0_GENOME,
        ope,
        target_slots=("likelihood_modulator.py", "leaf_evaluator.py"),
        lhs_samples=6,
        cma_generations=2,
        population_size=4,
        top_k=3,
    )
    assert tuned.dimensions > 0
    assert 1 <= len(tuned.elites) <= 3
    assert tuned.valid_count >= 1
    # Verify bounds preserved on every elite.
    for elite in tuned.elites:
        for slot in ("likelihood_modulator.py", "leaf_evaluator.py"):
            extracted = extract_slot_params(elite.genome.slots[slot])
            assert extracted is not None
            params, bounds = extracted
            for k, v in params.items():
                lo, hi = bounds[k]
                assert lo - 1e-9 <= v <= hi + 1e-9

    winner = promote_params_elites(tuned, lambda g: ope.evaluate(g).combined_score)
    assert winner is not None


# ---------------------------------------------------------------------------
# Stage 4C: Multi-child LocalPareto + crossover + ablate CLI
# ---------------------------------------------------------------------------
def test_local_pareto_multichild_and_crossover(tmp_path: Path) -> None:
    archive = TraceArchive(tmp_path)
    proposer = MetaHarnessProposer(archive=archive)
    rung0_calls = 0

    def rung0(genome) -> bool:
        nonlocal rung0_calls
        rung0_calls += 1
        return True

    backend = LocalParetoBackend(
        proposer,
        archive=archive,
        children_per_gen=3,
        crossover_prob=1.0,
        rung0_validator=rung0,
        seed=3,
    )

    def eval_fn(genome, scenarios):
        g = genome.generation
        # Alternate trade-off so multiple Pareto elites persist and cross over.
        obj_a = 0.5 + 0.08 * (g % 3) + 0.01 * len(genome.slots["likelihood_modulator.py"]) % 0.05
        obj_b = 0.8 - 0.05 * (g % 3) + 0.02 * (g >= 1)
        return BatchEvalResult.from_scenarios(
            genome.genome_id,
            [
                ScenarioResult(
                    scenario_id="s1",
                    score=0.5 * (obj_a + obj_b),
                    objectives={"a": obj_a, "b": obj_b},
                    reflective_cases=(
                        ReflectiveCase(
                            case_id=f"c-{g}",
                            target_slot="likelihood_modulator.py",
                            category="hindsight_belief_regret",
                            summary="Adjust likelihood modulation.",
                            severity=0.8,
                            metrics={"hindsight_regret": 0.4},
                        ),
                    ),
                )
            ],
        )

    result = backend.optimize(
        GEN0_GENOME,
        eval_fn,
        config=OptimizationConfig(
            generations=2,
            scenarios=("s1",),
            target_slots=("likelihood_modulator.py", "leaf_evaluator.py", "frontier_policy.py"),
        ),
    )
    assert len(result.history) == 1 + 2 * 3
    assert result.pareto_front
    assert all(rec.metadata.get("selected_slots") for rec in result.history[1:])


def test_ablate_cli_loo_aoi_and_grouped_shapley(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    champ_path = tmp_path / "champion.json"
    # Modify one .py slot and one .md slot so grouped Shapley has both groups.
    py_src = GEN0_GENOME.slots["leaf_evaluator.py"] + "\n# minor note\n"
    md_src = GEN0_GENOME.slots["strategic_playbook.md"] + "\n- Focus on safe margins.\n"
    champ = GEN0_GENOME.with_slots(
        {"leaf_evaluator.py": py_src, "strategic_playbook.md": md_src},
        genome_id="champ_test",
    )
    champ_path.write_text(json.dumps(champ.to_dict()), encoding="utf-8")
    out_path = tmp_path / "ablation.json"
    code = cli_main(
        [
            "ablate",
            "--env",
            "leduc",
            "--champion",
            str(champ_path),
            "--baseline",
            "gen0",
            "--presets",
            "standard",
            "--max-presets",
            "2",
            "--opponent",
            "naive",
            "--output",
            str(out_path),
        ]
    )
    assert code == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["command"] == "ablate"
    assert set(payload["changed_slots"]) == {"leaf_evaluator.py", "strategic_playbook.md"}
    assert "leaf_evaluator.py" in payload["leave_one_out"]
    assert "strategic_playbook.md" in payload["add_one_in"]
    shap = payload["grouped_shapley"]
    assert "py_slots" in shap and "md_slots" in shap and "interaction" in shap
    # Exact 2-player Shapley efficiency axiom: phi_py + phi_md == full_delta.
    assert abs((shap["py_slots"] + shap["md_slots"]) - payload["full_delta"]) <= 1e-5
    # Verify deal cache reused identical evaluations across ablations.
    assert payload["deal_cache_hits"] >= 1
