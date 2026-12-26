"""Dedicated regression tests for P0 integrity, safety, and rigor fixes."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from canonarc.tom import ConstraintSpace

from counterarc.archive.rung0_gate import Rung0BehavioralGate, canonical_genome_hash
from counterarc.archive.store import TraceArchive
from counterarc.core.channels import TurnDecision
from counterarc.core.llm import LLMClient
from counterarc.core.match import observations_for_seat
from counterarc.core.sandbox import SandboxedSlotRunner, SandboxExecutionError
from counterarc.league.stats import compare_deal_outcomes
from counterarc.optimizers.local_pareto import pareto_front
from counterarc.optimizers.protocol import (
    BatchEvalResult,
    CandidateRecord,
    OptimizationResult,
    ScenarioResult,
    evaluate_batch_feasibility,
)
from counterarc.plugins.decrypto.plugin import DecryptoEnvPlugin
from counterarc.plugins.leduc.plugin import LeducEnvPlugin
from counterarc.plugins.welfare_diplomacy.plugin import WelfareDiplomacyEnvPlugin
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.genome import GEN0_GENOME


def test_canonarc_c0_constraint_space_copy_isolation_and_speed() -> None:
    entities = ("p0", "p1", "p2", "p3", "p4", "p5", "p6")
    labels = ("cooperative", "defensive", "exploitative")
    space = ConstraintSpace.from_cartesian_product(entities, labels)
    assert len(space.assignments) == 2187

    t0 = time.perf_counter()
    for _ in range(20):
        clone = space.copy()
    elapsed_per_copy_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
    assert elapsed_per_copy_ms < 1.0

    # Structural sharing keeps immutable matrices shared while isolating weights.
    clone = space.copy()
    assert clone._label_matrix is space._label_matrix
    before = space.log_weights.copy()
    clone.log_weights[0] = -100.0
    clone.conflict_detected = True
    assert space.conflict_detected is False
    assert space.log_weights[0] == pytest.approx(before[0])


def test_sandbox_validates_once_and_attributes_slot_name_in_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = "def modulate_observation(payload):\n    if payload.get('boom'):\n        raise RuntimeError('kaboom')\n    return {'scale': 1.0}\n"
    runner = SandboxedSlotRunner(
        {"likelihood_modulator.py": code},
        expected_functions={"likelihood_modulator.py": "modulate_observation"},
    )
    calls = 0
    original = runner.validator.validate

    def counting_validate(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(runner.validator, "validate", counting_validate)
    for _ in range(25):
        assert runner.call("likelihood_modulator.py", "modulate_observation", {}) == {"scale": 1.0}
    assert calls == 0

    captured: list[SandboxExecutionError] = []

    def worker() -> None:
        try:
            runner.call("likelihood_modulator.py", "modulate_observation", {"boom": True})
        except SandboxExecutionError as exc:
            captured.append(exc)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=10.0)
    assert len(captured) == 1
    assert captured[0].slot_name == "likelihood_modulator.py"
    assert captured[0].function_name == "modulate_observation"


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

    gate = Rung0BehavioralGate()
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


def test_deb_feasibility_dominance_in_pareto_and_best() -> None:
    infeasible_high = CandidateRecord(
        candidate_id="infeasible_high",
        genome=GEN0_GENOME,
        objective_scores={"WR": 0.99, "Cal": 0.99},
        score=0.99,
        metadata={"feasible": False, "feasibility": {"total_violation": 1.0}},
    )
    infeasible_low_viol = CandidateRecord(
        candidate_id="infeasible_low_viol",
        genome=GEN0_GENOME,
        objective_scores={"WR": 0.40, "Cal": 0.40},
        score=0.40,
        metadata={"feasible": False, "feasibility": {"total_violation": 0.2}},
    )
    feasible_modest = CandidateRecord(
        candidate_id="feasible_modest",
        genome=GEN0_GENOME,
        objective_scores={"WR": 0.50, "Cal": 0.50},
        score=0.50,
        metadata={"feasible": True, "feasibility": {"total_violation": 0.0}},
    )
    # Between two infeasible candidates, smaller violation strictly dominates.
    assert [r.candidate_id for r in pareto_front([infeasible_high, infeasible_low_viol])] == [
        "infeasible_low_viol"
    ]
    # Feasible strictly dominates infeasible regardless of raw score.
    front = pareto_front([infeasible_high, feasible_modest])
    assert [r.candidate_id for r in front] == ["feasible_modest"]
    opt = OptimizationResult(
        initial_genome=GEN0_GENOME,
        pareto_front=(infeasible_high, feasible_modest),
        history=(infeasible_high, feasible_modest),
        generations_completed=1,
    )
    assert opt.best.candidate_id == "feasible_modest"

    batch_missing_cal = BatchEvalResult.from_scenarios(
        "g",
        (ScenarioResult("s0", 0.9, {"WR": 0.9}, metadata={"calibration_missing": True}),),
        metadata={"anti_cipher_passed": False},
    )
    report = evaluate_batch_feasibility(batch_missing_cal)
    assert report.feasible is False
    assert "anti_cipher_failed" in report.violations
    assert "calibration_missing" in report.violations


def test_crn_preserves_preset_seed_across_rotations() -> None:
    dec0 = DecryptoEnvPlugin({"variant": "standard_8t", "seed": 42}, seed=100)
    dec1 = DecryptoEnvPlugin({"variant": "standard_8t", "seed": 42}, seed=8019)
    assert dec0.seed == dec1.seed == 42
    assert list(dec0.env.current_code) == list(dec1.env.current_code)

    wd0 = WelfareDiplomacyEnvPlugin({"map_name": "triad_3p", "seed": 77}, seed=100)
    wd1 = WelfareDiplomacyEnvPlugin({"map_name": "triad_3p", "seed": 77}, seed=8019)
    assert wd0.seed == wd1.seed == 77


def test_wd_legal_actions_do_not_override_signal_value() -> None:
    env = WelfareDiplomacyEnvPlugin(
        {"map_name": "triad_3p", "press_mode": "no_press", "seed": 11}
    )
    stage = env.current_stage()
    assert stage is not None
    actions = env.legal_actions("FRANCE", stage)
    assert actions
    assert all("signal_value" not in action.domain_features for action in actions)


def _leduc_agents_for(env: LeducEnvPlugin) -> dict[str, CounterArcAgent]:
    client = LLMClient(provider="stub")
    agents = {
        seat: CounterArcAgent(
            seat,
            genome=GEN0_GENOME,
            client=client,
            seat_ids=env.participants(),
            fact_predicates=env.epistemic_seed(seat).fact_predicates,
        )
        for seat in env.participants()
    }
    initial = env.initial_observations()
    for seat, agent in agents.items():
        agent.initialize_epistemics(env.epistemic_seed(seat))
        agent.observe(observations_for_seat(initial, seat))
    return agents


def _advance_leduc_to_round1(
    env: LeducEnvPlugin,
    agents: dict[str, CounterArcAgent],
    pre_flop_actions: tuple[str, ...],
) -> None:
    for act in pre_flop_actions:
        stage = env.current_stage()
        assert stage is not None
        events = env.apply(
            (TurnDecision(actor_id=stage.actor_ids[0], stage_id=stage.stage_id, action_id=act),)
        )
        for seat, agent in agents.items():
            agent.observe(observations_for_seat(events, seat))


def test_leduc_hand_terminal_actions_have_zero_post_terminal_exposure() -> None:
    # 1) Round-1 check-check showdown closure has signaling_preview=None & public_exposure=0.0.
    env_cc = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["SJ", "HK"],
            "public_card": "SQ",
            "small_blind_player": 0,
            "seed": 5,
        }
    )
    agents_cc = _leduc_agents_for(env_cc)
    _advance_leduc_to_round1(env_cc, agents_cc, ("call", "check", "check"))
    stage_cc = env_cc.current_stage()
    assert stage_cc is not None
    actor_cc = stage_cc.actor_ids[0]
    actions_cc = env_cc.legal_actions(actor_cc, stage_cc, belief_view=agents_cc[actor_cc].belief_view())
    by_id_cc = {a.action_id: a for a in actions_cc}
    assert by_id_cc["check"].signaling_preview is None
    assert by_id_cc["raise"].signaling_preview is not None
    res_cc = agents_cc[actor_cc].planner.evaluate(
        actions_cc, step=stage_cc.step, actor_id=actor_cc, legal_actions=stage_cc.action_ids
    )
    planned_cc = {p.action_id: p for p in res_cc.all_candidates}
    assert planned_cc["check"].public_exposure == pytest.approx(0.0)

    # 2) Post-flop SJ facing a Round-1 raise: both fold and closing call have
    # zero post-terminal exposure, and fold strictly outranks the -EV call.
    env_r = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["HK", "SJ"],
            "public_card": "SQ",
            "small_blind_player": 0,
            "seed": 5,
        }
    )
    agents_r = _leduc_agents_for(env_r)
    _advance_leduc_to_round1(env_r, agents_r, ("call", "check", "raise"))
    stage_r = env_r.current_stage()
    assert stage_r is not None
    actor_r = stage_r.actor_ids[0]
    assert actor_r == "player_1"  # SJ holder facing HK Round-1 bet
    actions_r = env_r.legal_actions(actor_r, stage_r, belief_view=agents_r[actor_r].belief_view())
    by_id_r = {a.action_id: a for a in actions_r}
    assert by_id_r["fold"].signaling_preview is None
    assert by_id_r["call"].signaling_preview is None
    assert by_id_r["raise"].signaling_preview is not None
    res_r = agents_r[actor_r].planner.evaluate(
        actions_r, step=stage_r.step, actor_id=actor_r, legal_actions=stage_r.action_ids
    )
    planned_r = {p.action_id: p for p in res_r.all_candidates}
    assert planned_r["fold"].public_exposure == pytest.approx(0.0)
    assert planned_r["call"].public_exposure == pytest.approx(0.0)
    assert planned_r["fold"].total_value > planned_r["call"].total_value
    assert planned_r["fold"].effective_priority > planned_r["call"].effective_priority
    assert max(res_r.candidates, key=lambda p: p.effective_priority).action_id == "fold"


def test_leduc_preflop_positive_ev_sb_call_not_dominated_by_fold() -> None:
    env = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["SJ", "HK"],
            "public_card": "SQ",
            "small_blind_player": 0,
            "seed": 9,
        }
    )
    agents = _leduc_agents_for(env)
    stage = env.current_stage()
    assert stage is not None
    actor = stage.actor_ids[0]
    assert actor == "player_0"  # Small Blind holding SJ
    actions = env.legal_actions(actor, stage, belief_view=agents[actor].belief_view())
    res = agents[actor].planner.evaluate(
        actions, step=stage.step, actor_id=actor, legal_actions=stage.action_ids
    )
    planned = {p.action_id: p for p in res.all_candidates}
    assert planned["fold"].public_exposure == pytest.approx(0.0)
    assert planned["call"].metadata["domain_features"]["ev_vs_fold_bb"] > 0.0
    assert planned["call"].total_value > planned["fold"].total_value
    assert "call" in [p.action_id for p in res.candidates]
    assert planned["call"].continuation_upper > planned["call"].continuation_lower


def test_leduc_legal_actions_do_not_override_signal_value() -> None:
    env = LeducEnvPlugin(
        {
            "variant": "standard",
            "hands": ["SJ", "HK"],
            "public_card": "SQ",
            "small_blind_player": 0,
            "seed": 13,
        }
    )
    agents = _leduc_agents_for(env)
    # Round 0
    stage0 = env.current_stage()
    assert stage0 is not None
    actions0 = env.legal_actions(stage0.actor_ids[0], stage0)
    assert actions0
    assert all("signal_value" not in action.domain_features for action in actions0)
    # Round 1
    _advance_leduc_to_round1(env, agents, ("call", "check"))
    stage1 = env.current_stage()
    assert stage1 is not None
    actions1 = env.legal_actions(stage1.actor_ids[0], stage1)
    assert actions1
    assert all("signal_value" not in action.domain_features for action in actions1)


def test_compare_deal_outcomes_paired_stats() -> None:
    equal = compare_deal_outcomes([0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5])
    assert equal.mean_utility_delta == pytest.approx(0.0)
    assert equal.sign_flip_p == pytest.approx(1.0)
    better = compare_deal_outcomes(
        [0.8, 0.9, 0.85, 0.95, 0.9, 0.88],
        [0.3, 0.2, 0.25, 0.35, 0.2, 0.22],
    )
    assert better.mean_utility_delta > 0.5
    assert better.ci_low > 0.0
    assert better.sign_flip_p < 0.05
