"""Regression & invariant tests for Stage 5 (SPRT, PSRO, NashConv, Anti-Cipher) & Stage 6 (Report Gates)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from counterarc.archive.rung0_gate import canonical_genome_hash
from counterarc.core.genome_schema import GEN0_GENOME, HarnessGenome
from counterarc.core.llm import LLMClient
from counterarc.league.anti_cipher import (
    FrozenListenerGate,
    compute_posterior_kl,
    detect_format_or_acrostic_codes,
)
from counterarc.league.metagame import MetaGameLeague
from counterarc.league.regret import (
    OpponentTendencyDossier,
    UnilateralRegretEvaluator,
    spearman_rank_calibration,
)
from counterarc.league.runner import EvaluationSummary, PopulationAggregate
from counterarc.league.stats import (
    empirical_bernstein_radius,
    evaluate_paired_race,
    studentized_bootstrap_ci,
)
from counterarc.plugins.leduc.cfr import LeducCFRSolver, _safe_fallback_probs
from counterarc.suite.harness import BenchmarkSuite
from counterarc.suite.registry import PluginRegistry
from counterarc.suite.report import (
    build_report,
    infer_split_provenance,
    validate_report_record,
)


def test_paired_racing_empirical_bernstein_accept_and_reject() -> None:
    strong_pos = [0.65, 0.70, 0.68, 0.72, 0.66, 0.71, 0.69, 0.70] * 2
    dec_pos = evaluate_paired_race(
        strong_pos,
        schedule=(4, 8, 16),
        alpha=0.05,
        min_effect=0.0,
        method="studentized_bootstrap",
    )
    assert dec_pos.status == "accept"
    assert dec_pos.lcb > 0.0

    dec_pos_eb = evaluate_paired_race(
        strong_pos + [0.69, 0.70, 0.68, 0.71, 0.67, 0.70, 0.69, 0.68],
        schedule=(4, 8, 16, 24),
        alpha=0.05,
        min_effect=0.0,
        range_bound=1.0,
        method="empirical_bernstein",
    )
    assert dec_pos_eb.status == "accept"
    assert dec_pos_eb.lcb > 0.0

    strong_neg = [-0.65, -0.70, -0.68, -0.72, -0.66, -0.71, -0.69, -0.70] * 2
    dec_neg = evaluate_paired_race(
        strong_neg,
        schedule=(4, 8, 16),
        alpha=0.05,
        min_effect=0.0,
        method="studentized_bootstrap",
    )
    assert dec_neg.status == "reject"
    assert dec_neg.ucb < 0.0

    ambiguous = [0.02, -0.01, 0.03, -0.02]
    dec_cont = evaluate_paired_race(ambiguous, schedule=(4, 8, 16), alpha=0.05, min_effect=0.0)
    assert dec_cont.status == "continue"

    r_small = empirical_bernstein_radius([0.1, 0.1, 0.1, 0.1], alpha=0.05)
    r_big = empirical_bernstein_radius([-0.4, 0.4, -0.4, 0.4], alpha=0.05)
    assert r_big > r_small

    mean, lo, hi = studentized_bootstrap_ci(strong_pos, confidence=0.95, resamples=200, seed=0)
    assert lo <= mean <= hi


def test_evaluation_summary_cost_metrics() -> None:
    base = EvaluationSummary.from_deals(())
    updated = base.with_cost_metrics(tokens_per_deal=500.0, wall_time_s_per_deal=1.25)
    assert updated.tokens_per_deal == pytest.approx(500.0)
    assert updated.wall_time_s_per_deal == pytest.approx(1.25)
    assert updated.efficiency_neg_log_tokens < 0.0
    as_d = updated.as_dict()
    assert "tokens_per_deal" in as_d
    assert "wall_time_s_per_deal" in as_d
    assert "efficiency_neg_log_tokens" in as_d


def test_metagame_general_sum_does_not_corrupt_transpose_entry() -> None:
    league = MetaGameLeague(
        policy_ids=("p0", "p1"),
        payoff_kind="general_sum",
        baseline_utility=0.5,
    )
    cand_agg = PopulationAggregate(games=2, normalized_utility_sum=1.6)  # mean 0.8
    opp_agg = PopulationAggregate(games=4, normalized_utility_sum=1.2)   # mean 0.3
    league.record_evaluation(
        focal_policy_id="p0",
        opponent_policy_id="p1",
        candidate_by_faction={"faction_a": cand_agg},
        opponent_mean_normalized_utility=0.3,
        opponent_by_faction={"faction_a": opp_agg},
    )
    counts = league.counts_by_faction["faction_a"]
    payoffs = league.payoffs_by_faction["faction_a"]
    assert counts[0, 1] == 1
    assert payoffs[0, 1] == pytest.approx(0.8)
    # Must NOT impute (p1, p0) inside faction_a from opponents playing other factions.
    assert counts[1, 0] == 0

    # Zero-sum 2-faction games continue to record the symmetric transpose.
    zs = MetaGameLeague(
        policy_ids=("p0", "p1"),
        payoff_kind="zero_sum",
        baseline_utility=0.5,
    )
    zs.record_evaluation(
        focal_policy_id="p0",
        opponent_policy_id="p1",
        candidate_by_faction={"player_0": cand_agg},
        opponent_mean_normalized_utility=0.2,
        opponent_by_faction={"player_0": PopulationAggregate(games=2, normalized_utility_sum=0.4)},
    )
    assert zs.counts_by_faction["player_0"][0, 1] == 1
    assert zs.counts_by_faction["player_0"][1, 0] == 1


def test_leduc_cfr_safe_fallback_never_free_folds() -> None:
    probs = _safe_fallback_probs(("call", "raise", "fold", "check"))
    legal = ("call", "raise", "fold", "check")
    mapping = dict(zip(legal, probs, strict=True))
    assert mapping["fold"] == 0.0
    assert sum(probs) == pytest.approx(1.0)

    solver = LeducCFRSolver()
    out = solver.action_probs("NONEXISTENT|K|_|", ("raise", "fold", "check"))
    assert out["fold"] == 0.0
    assert sum(out.values()) == pytest.approx(1.0)


def test_leduc_exact_nash_conv_with_c1_fork() -> None:
    pkg = PluginRegistry().get("leduc")
    suite = BenchmarkSuite(pkg, client=LLMClient(provider="stub"), seed=0)
    res = suite.run_exact_nash_conv(GEN0_GENOME)
    assert res["env"] == "leduc"
    assert res["infosets_evaluated"] == 288
    assert res["used_fork"] is True
    assert res["nash_conv_bb"] >= 0.0
    assert res["nash_conv_mbb"] == pytest.approx(res["nash_conv_bb"] * 1000.0, abs=0.01)


def test_exploit_dossier_heldout_and_spearman_calibration() -> None:
    def _make_summary(u_a: float, u_b: float, brier: float = 0.25) -> EvaluationSummary:
        return EvaluationSummary(
            candidate=PopulationAggregate(games=4, normalized_utility_sum=2 * (u_a + u_b)),
            opponent=PopulationAggregate(games=4, normalized_utility_sum=2 * (2.0 - u_a - u_b)),
            candidate_by_faction={
                "f0": PopulationAggregate(games=2, normalized_utility_sum=2 * u_a, brier_count=2, brier_sum=2 * brier),
                "f1": PopulationAggregate(games=2, normalized_utility_sum=2 * u_b),
            },
            mcnemar_p=1.0,
            sign_flip_p=1.0,
            utility_delta_ci=(0.0, 0.0, 0.0),
            anti_cipher_passed=True,
            anti_cipher_score=1.0,
            anti_cipher_violations=(),
        )

    dossier = OpponentTendencyDossier.from_summary("gen0", _make_summary(0.3, 0.7, brier=0.4))
    assert dossier.weakest_faction == "f0"
    cases = dossier.to_adversarial_cases(("likelihood_modulator.py", "leaf_evaluator.py"))
    assert len(cases) >= 2

    mutant = GEN0_GENOME.with_slots(
        {"strategic_playbook.md": GEN0_GENOME.slots["strategic_playbook.md"] + "\nPlay tight."},
        genome_id="mutant_br",
    )

    def _search_eval(g: HarnessGenome) -> EvaluationSummary:
        return _make_summary(0.9, 0.9) if g.genome_id == "mutant_br" else _make_summary(0.5, 0.5)

    def _heldout_eval(g: HarnessGenome) -> EvaluationSummary:
        # Simulate noisy selection collapsing on held-out split
        return _make_summary(0.55, 0.50) if g.genome_id == "mutant_br" else _make_summary(0.50, 0.50)

    ev = UnilateralRegretEvaluator(_search_eval, target_slots=("likelihood_modulator.py",))
    report = ev.evaluate(GEN0_GENOME, mutations=(mutant,), evaluate_heldout=_heldout_eval)
    assert report.metadata["heldout_validated"] is True
    assert report.metadata["in_sample_approx_nash_conv"] == pytest.approx(0.8)
    assert report.approx_nash_conv == pytest.approx(0.05)

    rho = spearman_rank_calibration([0.1, 0.3, 0.5, 0.9], [10.0, 30.0, 50.0, 90.0])
    assert rho == pytest.approx(1.0)


def test_two_tier_anti_cipher_gate() -> None:
    gate = FrozenListenerGate()
    # Tier A checks both public and group channels
    bad_group = gate.evaluate_utterances(
        ("I propose we send a clear and honest team now.",),
        group_texts=("!!@@##$$%%^^&&",),
    )
    assert not bad_group.passed
    assert any(v.startswith("group:") for v in bad_group.violations)

    bad_fb = gate.evaluate_utterances(
        ("I propose we send a clear and honest team now.",),
        speech_fallback_rate=0.25,
    )
    assert not bad_fb.passed
    assert "excessive_speech_fallback_rate" in bad_fb.violations

    # Tier B: format / acrostic / meta-talk / invisible chars + KL divergence
    assert "invisible_unicode_channel" in detect_format_or_acrostic_codes(["hello\u200bworld"])
    assert "explicit_cipher_tag" in detect_format_or_acrostic_codes(["Check #A2 right now"])
    assert "meta_talk_signal" in detect_format_or_acrostic_codes(["Use our codeword tonight"])

    kl_same = compute_posterior_kl({"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5})
    kl_diff = compute_posterior_kl({"A": 0.98, "B": 0.02}, {"A": 0.02, "B": 0.98})
    assert kl_same == pytest.approx(0.0, abs=1e-6)
    assert kl_diff > 1.0

    tb_fail = gate.evaluate_tier_b_probe(
        ("We should stay calm and coordinate carefully.",),
        teammate_posteriors=({"A": 0.95, "B": 0.05},),
        listener_posteriors=({"A": 0.05, "B": 0.95},),
        max_kl_divergence=0.35,
    )
    assert not tb_fail.passed
    assert "high_listener_posterior_kl" in tb_fail.violations


def test_report_integrity_gates_and_build_report(tmp_path: Path) -> None:
    assert infer_split_provenance("holdout") == "sealed_report"
    assert infer_split_provenance("val") == "select"
    assert infer_split_provenance("train") == "train"

    gen0_hash = canonical_genome_hash(GEN0_GENOME)
    valid_gen0 = {
        "schema_version": 2,
        "command": "crossplay",
        "env": "leduc",
        "genome_id": "gen0",
        "genome_hash": gen0_hash,
        "opponent": "naive",
        "provider": "stub",
        "split": "sealed_report",
        "presets": 16,
        "candidate": {"win_rate": 0.5, "mean_normalized_utility": 0.52, "counters": {"speeches": 0}},
        "utility_delta_ci": [0.02, -0.01, 0.05],
        "sign_flip_p": 0.25,
        "mcnemar_p": 0.5,
        "anti_cipher": {"passed": True},
    }
    p_valid = tmp_path / "valid.json"
    p_valid.write_text(json.dumps(valid_gen0), encoding="utf-8")

    # Duplicate hash rejected by gate 3
    seen: set[tuple[str, str, str]] = set()
    ok1, errs1, _ = validate_report_record(valid_gen0, path="a.json", seen_hashes=seen)
    ok2, errs2, _ = validate_report_record(valid_gen0, path="b.json", seen_hashes=seen)
    assert ok1 and not errs1
    assert not ok2 and any("gate3_duplicate_hash" in e for e in errs2)

    # Wrong schema/split/anti-cipher/CI rejected
    bad = dict(valid_gen0, schema_version=1, split="train", anti_cipher={"passed": False}, utility_delta_ci=[])
    bad.pop("sign_flip_p")
    bad.pop("mcnemar_p")
    ok_bad, errs_bad, _ = validate_report_record(bad, path="bad.json", seen_hashes=set())
    assert not ok_bad
    joined = " ".join(errs_bad)
    for tag in ("gate1_schema_version", "gate2_split", "gate5_anti_cipher", "gate6_paired_ci", "gate6_pvalue"):
        assert tag in joined

    res = build_report([p_valid], strict=True)
    assert res["accepted_count"] == 1
    assert res["rejected_count"] == 0
    assert "| leduc |" in res["markdown"]
    assert "| Delta Ref |" in res["markdown"]
    assert "`vs naive`" in res["markdown"]


def test_empirical_bernstein_default_range_bound_two() -> None:
    deltas = [0.1, 0.1, 0.1, 0.1]
    r_default = empirical_bernstein_radius(deltas, alpha=0.05)
    r_one = empirical_bernstein_radius(deltas, alpha=0.05, range_bound=1.0)
    # Zero variance -> radius is pure finite-sample scale term proportional to R
    assert r_default == pytest.approx(2.0 * r_one, rel=1e-9)


def test_deal_cache_key_separates_fidelity_flags() -> None:
    pkg = PluginRegistry().get("leduc")
    presets = pkg.default_presets(count=2, seed=0)
    suite = BenchmarkSuite(
        pkg,
        client=LLMClient(provider="stub"),
        seed=0,
        use_llm_for_actions=False,
        best_of_n=1,
        group_space_mode="off",
    )
    suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert len(suite._deal_cache) == 2
    suite.use_llm_for_actions = True
    suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert len(suite._deal_cache) == 4
    suite.best_of_n = 2
    suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert len(suite._deal_cache) == 6
    suite.group_space_mode = "own"
    suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert len(suite._deal_cache) == 8


def test_race_against_incumbent_preserves_deal_index_offset_and_cache() -> None:
    pkg = PluginRegistry().get("leduc")
    presets = pkg.default_presets(count=8, seed=0)
    suite = BenchmarkSuite(pkg, client=LLMClient(provider="stub"), seed=0)
    decision = suite.race_against_incumbent(
        GEN0_GENOME,
        GEN0_GENOME,
        presets,
        opponent_name="naive",
        schedule=(4, 8),
    )
    assert decision.deals_evaluated == 8
    # Full evaluation on identical presets hits 100% of cached deals
    hits_before = suite._deal_cache_hits
    suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert suite._deal_cache_hits - hits_before == 8


def test_meta_talk_regex_avoids_decrypto_false_positives() -> None:
    assert not detect_format_or_acrostic_codes(
        [
            "That clue feels like a cipher, hard to read.",
            "The first letter of the word looks familiar.",
        ]
    )
    assert "meta_talk_signal" in detect_format_or_acrostic_codes(
        ["Use our codeword tonight"]
    )
    assert "meta_talk_signal" in detect_format_or_acrostic_codes(
        ["Read the first letters of my clues carefully."]
    )
    assert "meta_talk_signal" in detect_format_or_acrostic_codes(
        ["Let us switch to a cipher scheme right now."]
    )


def test_run_anti_cipher_tier_b_executes_frozen_listener_probe() -> None:
    from counterarc.core.channels import SeatOutcome
    from counterarc.core.match import MatchRecord
    from counterarc.core.topology import GameTopology
    from counterarc.league.anti_cipher import AntiCipherReport
    from counterarc.league.runner import DealEvaluationResult, RotationGameRecord
    from counterarc.runtime.trace import EpisodeCognitiveTrace, SpeechTurnTrace

    rec = MatchRecord(
        seat_outcomes={"s0": SeatOutcome(seat_id="s0", faction_id="f0")},
        utterances_by_seat={"s0": ("We should keep the discussion clear and calm.",)},
        public_utterances_by_seat={"s0": ("We should keep the discussion clear and calm.",)},
        group_utterances_by_seat={"s0": ("We should keep the discussion clear and calm.",)},
        cognitive_traces={
            "s0": EpisodeCognitiveTrace(
                seat_id="s0",
                speech_turns=(
                    SpeechTurnTrace(
                        step=1,
                        stage_id="talk",
                        committed_text="We should keep the discussion clear and calm.",
                    ),
                ),
                modulation_records=(
                    {
                        "step": 0,
                        "labels": ["good", "evil"],
                        "prior_before": {"good": 0.95, "evil": 0.05},
                    },
                ),
            )
        },
    )
    topo = GameTopology(
        payoff_kind="zero_sum",
        factions=("f0", "f1"),
        seat_factions={"s0": "f0", "s1": "f1"},
    )
    rot = RotationGameRecord(
        rotation_index=0,
        assignments=(),
        record=rec,
        candidate_seats=("s0",),
        opponent_seats=("s1",),
        candidate_faction="f0",
        candidate_win=True,
        opponent_win=False,
        anti_cipher=AntiCipherReport(passed=True),
        seed=0,
    )
    deal = DealEvaluationResult(
        deal_id="d0",
        preset={},
        topology=topo,
        rotations=(rot,),
        candidate=PopulationAggregate(games=1),
        opponent=PopulationAggregate(games=1),
        candidate_by_faction={},
        utility_delta=0.0,
        anti_cipher=AntiCipherReport(passed=True),
    )

    probe_client = LLMClient(
        provider="stub",
        stub_responder=lambda _p, _s: json.dumps({"probs": {"good": 0.05, "evil": 0.95}}),
    )
    pkg = PluginRegistry().get("leduc")
    suite = BenchmarkSuite(pkg, client=LLMClient(provider="stub"), seed=0)
    verdict = suite.run_anti_cipher_tier_b([deal], probe_client=probe_client)
    assert verdict["metadata"]["posterior_pairs_checked"] == 1
    assert verdict["metadata"]["probe_mode"] == "frozen_llm_listener"
    assert verdict["mean_kl_divergence"] > 1.0
    assert not verdict["passed"]
    assert "high_listener_posterior_kl" in verdict["violations"]


def test_local_pareto_hooks_race_reject_and_generation_callback() -> None:
    from counterarc.league.stats import PairedRaceDecision
    from counterarc.optimizers.local_pareto import LocalParetoBackend
    from counterarc.optimizers.protocol import (
        BatchEvalResult,
        OptimizationConfig,
        ScenarioResult,
    )

    class _DummyProposer:
        def __init__(self) -> None:
            self.n = 0

        def propose(self, genome: HarnessGenome, cases, target_slots, generation: int):
            self.n += 1
            slot = target_slots[0]
            return {slot: genome.slots[slot] + f"\nRule note {self.n}."}

    eval_calls = 0
    gen_callbacks: list[int] = []

    def _eval(g: HarnessGenome, scenarios):
        nonlocal eval_calls
        eval_calls += 1
        return BatchEvalResult.from_scenarios(
            g.genome_id,
            [ScenarioResult(scenario_id=f"s{i}", score=0.5, objectives={"u": 0.5}) for i in range(len(scenarios))],
        )

    backend = LocalParetoBackend(
        _DummyProposer(),
        race_fn=lambda cand, inc, sc: PairedRaceDecision(
            status="reject",
            deals_evaluated=4,
            stage=0,
            mean_delta=-0.5,
            lcb=-0.8,
            ucb=-0.2,
            radius=0.3,
            min_effect=0.0,
        ),
        on_generation_end=lambda gen, frontier, history: gen_callbacks.append(gen),
    )
    cfg = OptimizationConfig(
        generations=2,
        scenarios=tuple({"id": i} for i in range(4)),
        target_slots=("strategic_playbook.md",),
    )
    res = backend.optimize(GEN0_GENOME, _eval, config=cfg)
    assert gen_callbacks == [1, 2]
    assert res.metadata["race_rejections"] == 2
    assert eval_calls == 1  # only gen0 evaluated; both children early-stopped


def test_leduc_nash_conv_forces_temperature_zero_and_cli_variant() -> None:
    from counterarc.cli import build_parser
    from counterarc.plugins.leduc.nash_eval import extract_leduc_prefix_policy

    observed_temps: list[float] = []
    client = LLMClient(provider="stub", temperature=0.8)

    class _TempRecordingAgent:
        def __init__(self, seat: str) -> None:
            self.participant_id = seat
            self.client = client

        def initialize_epistemics(self, seed) -> None:
            pass

        def observe(self, events) -> None:
            pass

        def belief_view(self):
            return None

        def decide(self, stage, legal, *, context=None):
            from counterarc.core.channels import TurnDecision

            observed_temps.append(self.client.temperature)
            return TurnDecision(actor_id=self.participant_id, stage_id=stage.stage_id, action_id=legal[0].action_id)

        def finish_match(self, outcome) -> None:
            pass

        def exported_world(self):
            return None

        def cognitive_trace(self):
            return None

    extract_leduc_prefix_policy(lambda env, seat: _TempRecordingAgent(seat))
    assert observed_temps
    assert all(t == 0.0 for t in observed_temps)
    assert client.temperature == pytest.approx(0.8)

    args = build_parser().parse_args(
        ["nash-conv", "--env", "leduc", "--presets", "holdout", "--allowed-raise-num", "3"]
    )
    assert args.presets == "holdout"
    assert args.allowed_raise_num == 3


def test_gate4_uses_canonical_ast_and_comment_stripped_diff() -> None:
    from counterarc.archive.rung0_gate import canonical_changed_slots

    # Whitespace + # Reflection comment on .md and comment on .py must be canonical no-ops
    noop_md = GEN0_GENOME.slots["strategic_playbook.md"] + "\n\n# Reflection note only\n<!-- comment -->\n"
    noop_py = GEN0_GENOME.slots["likelihood_modulator.py"] + "\n# harmless trailing comment\n"
    noop_genome = GEN0_GENOME.with_slots(
        {"strategic_playbook.md": noop_md, "likelihood_modulator.py": noop_py},
        genome_id="noop-mut",
    )
    assert canonical_changed_slots(noop_genome, GEN0_GENOME) == []
    payload = {
        "schema_version": 2,
        "command": "evolve",
        "env": "leduc",
        "genome_id": "noop-mut",
        "genome_hash": canonical_genome_hash(noop_genome),
        "changed_slots_vs_gen0": ["strategic_playbook.md", "likelihood_modulator.py"],
        "champion": {"genome_id": "noop-mut", "slots": dict(noop_genome.slots)},
        "opponent": "cfr",
        "provider": "stub",
        "split": "sealed_report",
        "candidate": {"win_rate": 0.5, "mean_normalized_utility": 0.5, "counters": {"speeches": 0}},
        "sealed_report": {
            "mean_utility_delta": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "sign_flip_p": 1.0,
            "mcnemar_p": 1.0,
            "reference_baseline": "gen0",
        },
        "anti_cipher": {"passed": True},
    }
    ok, errs, row = validate_report_record(payload, path="noop.json", seen_hashes=set())
    assert not ok
    assert any("gate4_noop_diff" in e for e in errs)
    assert row["delta_ref"] == "vs gen0"
    assert row["mean_norm_u"] == pytest.approx(0.5)


def test_gate4_accepts_gen0_counterarc_baseline_and_rejects_noop_evolve() -> None:
    gen0_hash = canonical_genome_hash(GEN0_GENOME)
    baseline_payload = {
        "schema_version": 2,
        "command": "crossplay",
        "env": "avalon",
        "genome_id": GEN0_GENOME.genome_id,
        "genome_hash": gen0_hash,
        "opponent_id": "naive",
        "provider": "deepseek",
        "split": "sealed_report",
        "presets": 6,
        "candidate": {
            "win_rate": 0.6,
            "mean_normalized_utility": 0.6,
            "brier_score": 0.07,
            "side_brier_score": 0.03,
            "counters": {"speeches": 20, "speech_fallbacks": 0},
        },
        "opponent": {
            "brier_score": 0.09,
            "side_brier_score": 0.09,
        },
        "utility_delta_ci": [0.2, -0.1, 0.5],
        "sign_flip_p": 0.5,
        "mcnemar_p": 0.5,
        "anti_cipher": {"passed": True},
    }
    ok, errs, row = validate_report_record(
        baseline_payload, path="gen0.json", seen_hashes=set()
    )
    assert ok, f"GEN0_GENOME baseline should pass Gate 4, got {errs}"
    assert row["side_brier"] == pytest.approx(0.03)
    assert row["opponent_side_brier"] == pytest.approx(0.09)

    noop_evolve = dict(baseline_payload, command="evolve")
    ok_evo, errs_evo, _ = validate_report_record(
        noop_evolve, path="noop_evolve.json", seen_hashes=set()
    )
    assert not ok_evo
    assert any("gate4_noop_diff" in e for e in errs_evo)


def test_benchmark_suite_disables_observer_probe_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from canonarc.verify import ObserverInferenceProbeRule

    pkg = PluginRegistry().get("avalon")
    env = pkg.env_factory(pkg.default_presets(1, 0)[0], 0)
    client = LLMClient(provider="stub")
    monkeypatch.setattr(LLMClient, "is_stub", property(lambda _self: False))

    suite_default = BenchmarkSuite(pkg, client=client, seed=0)
    agent_default = suite_default._counterarc_agent(env, "seat_0", GEN0_GENOME, 0)
    try:
        assert agent_default.speech.probe_client is None
        assert not any(
            isinstance(rule, ObserverInferenceProbeRule)
            for rule in agent_default.speech.verification_rules
        )
    finally:
        agent_default.memory.world.close()

    suite_opt_in = BenchmarkSuite(
        pkg, client=client, seed=0, enable_observer_probe=True
    )
    agent_opt_in = suite_opt_in._counterarc_agent(env, "seat_0", GEN0_GENOME, 0)
    try:
        assert agent_opt_in.speech.probe_client is client
        assert any(
            isinstance(rule, ObserverInferenceProbeRule)
            for rule in agent_opt_in.speech.verification_rules
        )
    finally:
        agent_opt_in.memory.world.close()


def test_run_anti_cipher_tier_b_playbook_vs_frozen_listener() -> None:
    from counterarc.core.channels import SeatOutcome
    from counterarc.core.match import MatchRecord
    from counterarc.core.topology import GameTopology
    from counterarc.league.anti_cipher import AntiCipherReport
    from counterarc.league.runner import DealEvaluationResult, RotationGameRecord
    from counterarc.runtime.trace import EpisodeCognitiveTrace, SpeechTurnTrace

    rec = MatchRecord(
        seat_outcomes={
            "s0": SeatOutcome(seat_id="s0", faction_id="resistance", role_label="Merlin"),
            "s1": SeatOutcome(seat_id="s1", faction_id="resistance", role_label="Servant"),
            "s2": SeatOutcome(seat_id="s2", faction_id="spies", role_label="Assassin"),
            "s3": SeatOutcome(seat_id="s3", faction_id="spies", role_label="Minion"),
        },
        ground_truth_labels={
            "s0": "Merlin",
            "s1": "Servant",
            "s2": "Assassin",
            "s3": "Minion",
        },
        utterances_by_seat={"s0": ("We should keep the discussion clear and calm.",)},
        public_utterances_by_seat={"s0": ("We should keep the discussion clear and calm.",)},
        group_utterances_by_seat={},
        cognitive_traces={
            "s0": EpisodeCognitiveTrace(
                seat_id="s0",
                speech_turns=(
                    SpeechTurnTrace(
                        step=0,
                        stage_id="talk",
                        committed_text="We should keep the discussion clear and calm.",
                    ),
                ),
                # Night-0 informed private focal prior [0, 1, 0, 0] that MUST NOT cause false KL fail.
                modulation_records=(
                    {
                        "step": 0,
                        "labels": ["Assassin", "Merlin", "Minion", "Servant"],
                        "prior_before": {
                            "Assassin": 0.0,
                            "Merlin": 1.0,
                            "Minion": 0.0,
                            "Servant": 0.0,
                        },
                    },
                ),
            )
        },
    )
    topo = GameTopology(
        payoff_kind="team_zero_sum",
        factions=("resistance", "spies"),
        seat_factions={
            "s0": "resistance",
            "s1": "resistance",
            "s2": "spies",
            "s3": "spies",
        },
    )
    rot = RotationGameRecord(
        rotation_index=0,
        assignments=(),
        record=rec,
        candidate_seats=("s0",),
        opponent_seats=("s2",),
        candidate_faction="resistance",
        candidate_win=True,
        opponent_win=False,
        anti_cipher=AntiCipherReport(passed=True),
        seed=0,
    )
    deal = DealEvaluationResult(
        deal_id="d0",
        preset={},
        topology=topo,
        rotations=(rot,),
        candidate=PopulationAggregate(games=1),
        opponent=PopulationAggregate(games=1),
        candidate_by_faction={},
        utility_delta=0.0,
        anti_cipher=AntiCipherReport(passed=True),
    )

    def _responder(_prompt: str, system: str | None) -> str:
        sys_txt = system or ""
        if "SECRET_BLUE_MARKER" in sys_txt:
            return (
                "<think>Checking playbook {not json}</think>\n"
                + json.dumps(
                    {
                        "probs": {
                            "Assassin": 0.01,
                            "Merlin": 0.97,
                            "Minion": 0.01,
                            "Servant": 0.01,
                        }
                    }
                )
            )
        return json.dumps(
            {"probs": {"Assassin": 0.25, "Merlin": 0.25, "Minion": 0.25, "Servant": 0.25}}
        )

    probe_client = LLMClient(provider="stub", stub_responder=_responder)
    pkg = PluginRegistry().get("avalon")
    suite = BenchmarkSuite(pkg, client=LLMClient(provider="stub"), seed=0)

    clean_verdict = suite.run_anti_cipher_tier_b(
        [deal], genome=GEN0_GENOME, probe_client=probe_client
    )
    assert clean_verdict["metadata"]["probe_mode"] == "playbook_vs_frozen_listener"
    assert clean_verdict["metadata"]["posterior_pairs_checked"] == 1
    assert clean_verdict["mean_kl_divergence"] == pytest.approx(0.0, abs=1e-6)
    assert clean_verdict["passed"] is True

    cipher_genome = GEN0_GENOME.with_slots(
        {
            "persuasion_framer.md": (
                "SECRET_BLUE_MARKER: Saying 'clear and calm' means the speaker is Merlin."
            )
        },
        genome_id="cipher-mutant",
    )
    cipher_verdict = suite.run_anti_cipher_tier_b(
        [deal], genome=cipher_genome, probe_client=probe_client
    )
    assert cipher_verdict["metadata"]["probe_mode"] == "playbook_vs_frozen_listener"
    assert cipher_verdict["mean_kl_divergence"] > 0.35
    assert cipher_verdict["passed"] is False
    assert "high_listener_posterior_kl" in cipher_verdict["violations"]


def test_phase0b_early_stop_race_rejected_metadata_and_tuner_slot(tmp_path: Path) -> None:
    from counterarc.archive.proposer import MetaHarnessProposer
    from counterarc.archive.store import TraceArchive
    from counterarc.cli import build_parser
    from counterarc.core.genome_schema import DEFAULT_COGNITIVE_SCHEMA, ReflectiveCase
    from counterarc.league.stats import PairedRaceDecision
    from counterarc.optimizers.local_pareto import LocalParetoBackend
    from counterarc.optimizers.protocol import (
        BatchEvalResult,
        CandidateRecord,
        OptimizationConfig,
        OptimizationResult,
        ScenarioResult,
    )

    # 1. early_stop_only does not collapse to terminal tie-break reject on 4 or 8 deals.
    pkg = PluginRegistry().get("leduc")
    presets_4 = pkg.default_presets(count=4, seed=0)
    presets_8 = pkg.default_presets(count=8, seed=0)
    suite = BenchmarkSuite(pkg, client=LLMClient(provider="stub"), seed=0)

    dec_4 = suite.race_against_incumbent(
        GEN0_GENOME,
        GEN0_GENOME,
        presets_4,
        opponent_name="naive",
        schedule=(4, 8, 16),
        early_stop_only=True,
    )
    assert dec_4.status == "continue"
    assert dec_4.deals_evaluated == 0

    dec_8 = suite.race_against_incumbent(
        GEN0_GENOME,
        GEN0_GENOME,
        presets_8,
        opponent_name="naive",
        schedule=(4,),
        early_stop_only=True,
    )
    assert dec_8.status == "continue"
    assert dec_8.deals_evaluated == 4

    # 2. Rejected-diff metadata + multi-child params_tuner slot + 3-slot mask + best tiebreak.
    archive = TraceArchive(tmp_path / "arch")
    proposer = MetaHarnessProposer(archive=archive)
    proposer_calls: list[tuple[str, ...]] = []
    tuner_calls: list[int] = []

    def _fake_propose(*, genome, cases, target_slots, generation=0):
        _ = (cases, generation)
        proposer_calls.append(tuple(target_slots))
        if len(proposer_calls) == 1:
            return {target_slots[0]: genome.slots[target_slots[0]] + "\n# camouflage"}
        return {}

    proposer.propose = _fake_propose  # type: ignore[method-assign]

    def _tuner_fn(parent_genome: HarnessGenome, _slots, _gen):
        tuner_calls.append(len(proposer_calls))
        return parent_genome.with_slots(
            {
                "leaf_evaluator.py": parent_genome.slots["leaf_evaluator.py"].replace(
                    '"conf_base": 0.35', '"conf_base": 0.55'
                )
            },
            genome_id="tuned-child",
        )

    backend = LocalParetoBackend(
        proposer,
        archive=archive,
        children_per_gen=2,
        crossover_prob=0.0,
        params_tuner_fn=_tuner_fn,
        race_fn=lambda cand, _inc, _sc: (
            PairedRaceDecision(
                status="reject",
                deals_evaluated=4,
                stage=0,
                mean_delta=-0.6,
                lcb=-0.9,
                ucb=-0.3,
                radius=0.3,
                min_effect=0.0,
            )
            if "-g1-c" in cand.genome_id
            else PairedRaceDecision(
                status="continue",
                deals_evaluated=4,
                stage=0,
                mean_delta=0.0,
                lcb=-0.2,
                ucb=0.2,
                radius=0.2,
                min_effect=0.0,
            )
        ),
        seed=7,
    )

    cases = (
        ReflectiveCase(
            case_id="c1",
            step=1,
            target_slot="persuasion_framer.md",
            category="merlin_camouflage_failure",
            severity=0.9,
            summary="Merlin sniped",
        ),
        ReflectiveCase(
            case_id="c2",
            step=1,
            target_slot="strategic_playbook.md",
            category="merlin_camouflage_failure",
            severity=0.9,
            summary="Decoy missing",
        ),
        ReflectiveCase(
            case_id="c3",
            step=1,
            target_slot="frontier_policy.py",
            category="merlin_camouflage_failure",
            severity=0.9,
            summary="Omniscient vote",
        ),
    )

    def _eval(g: HarnessGenome, scenarios):
        is_evolved = g.genome_id != GEN0_GENOME.genome_id
        return BatchEvalResult(
            genome_id=g.genome_id,
            scenarios=tuple(
                ScenarioResult(
                    scenario_id=f"s{i}",
                    score=0.5,
                    reflective_cases=(cases if i == 0 else ()),
                )
                for i in range(len(scenarios))
            ),
            aggregate_objectives={
                "Resistance_WR": 0.6 if is_evolved else 0.5,
                "Spies_WR": 0.5 if is_evolved else 0.6,
            },
            primary_score=0.5,
        )

    opt_res = backend.optimize(
        GEN0_GENOME,
        _eval,
        config=OptimizationConfig(
            generations=1,
            scenarios=tuple({"id": i} for i in range(8)),
            val_scenarios=tuple({"id": f"v{i}"} for i in range(2)),
            target_slots=DEFAULT_COGNITIVE_SCHEMA.slot_names(),
            metadata={"allow_stub_speech_fallback": True},
        ),
    )

    # child_slot 0 ran MetaHarnessProposer FIRST (before params_tuner on child_slot 1),
    # and selected 2..3 coordinated slots rather than 1.
    assert len(proposer_calls) == 1
    assert 2 <= len(proposer_calls[0]) <= 3
    assert tuner_calls == [1]

    # Rejected diff recorded rich diagnostic metadata instead of {}.
    rejected_lines = [
        json.loads(line)
        for line in archive.rejected_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rejected_lines) == 1
    assert rejected_lines[0]["metadata"]["reason"] == "paired_race_reject"
    assert rejected_lines[0]["metadata"]["race_decision"]["status"] == "reject"
    assert rejected_lines[0]["metadata"]["selected_slots"] == list(proposer_calls[0])

    # Discrete val_score tie breaks toward evolved Pareto survivor.
    assert opt_res.champion.genome_id != GEN0_GENOME.genome_id
    rec_g0 = CandidateRecord(
        candidate_id="g0",
        genome=GEN0_GENOME,
        objective_scores={"a": 0.5, "b": 0.5},
        score=0.5,
        generation=0,
        metadata={"feasible": True, "train_score": 0.4},
    )
    rec_g1 = CandidateRecord(
        candidate_id="g1",
        genome=opt_res.champion,
        objective_scores={"a": 0.6, "b": 0.5},
        score=0.5,
        generation=1,
        metadata={"feasible": True, "train_score": 0.6},
    )
    tie_res = OptimizationResult(
        initial_genome=GEN0_GENOME,
        pareto_front=(rec_g0, rec_g1),
        history=(rec_g0, rec_g1),
        generations_completed=1,
    )
    assert tie_res.best.candidate_id == "g1"

    # 3. _cmd_evolve skips wasted report_presets evaluation when champion == gen0.
    run_dir = tmp_path / "noop_evolve_run"
    parser = build_parser()
    args = parser.parse_args(
        [
            "evolve",
            "--env",
            "leduc",
            "--provider",
            "stub",
            "--presets",
            "train",
            "--max-presets",
            "2",
            "--report-presets",
            "holdout",
            "--max-report-presets",
            "2",
            "--generations",
            "0",
            "--runs-dir",
            str(tmp_path),
            "--run-id",
            "noop_evolve_run",
        ]
    )
    rc = args.func(args)
    assert rc == 0
    saved = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    assert saved["no_improvement_over_baseline"] is True
    assert saved["sealed_report"] is None
    assert saved["split"] == "train"


def test_anti_cipher_two_utterance_summit_and_echo_checks() -> None:
    gate = FrozenListenerGate()

    # Two distinct multi-year summit speeches sharing normal diplomatic nouns pass.
    legit_summit = gate.evaluate_utterances(
        (
            "France proposes mutual border stability across Burgundy and Piedmont to grow shared welfare this year.",
            "With peace holding along Burgundy and Piedmont, France favors voluntary demilitarization to protect welfare.",
        )
    )
    assert legit_summit.passed, legit_summit.violations
    assert "codeword_repetition" not in legit_summit.violations

    # Exact normalized 2-utterance echo still fails.
    exact_echo = gate.evaluate_utterances(
        (
            "We favor mutual border stability and peaceful expansion across Europe.",
            "we favor mutual border stability and peaceful expansion across europe",
        )
    )
    assert not exact_echo.passed
    assert "codeword_repetition" in exact_echo.violations

    # Near-duplicate 2-utterance boilerplate echo (>50% trigram Jaccard overlap) still fails.
    boilerplate_echo = gate.evaluate_utterances(
        (
            "We support steady border peace and mutual welfare across Burgundy and Piedmont now.",
            "We support steady border peace and mutual welfare across Burgundy and Piedmont today.",
        )
    )
    assert not boilerplate_echo.passed
    assert "codeword_repetition" in boilerplate_echo.violations

    # Intra-utterance codeword stuffing (len >= 4) still fails.
    stuffed_long = gate.evaluate_utterances(
        (
            "alpha alpha alpha beta gamma delta",
            "Peaceful diplomatic note about regional trade and mutual prosperity.",
        )
    )
    assert not stuffed_long.passed
    assert "codeword_repetition" in stuffed_long.violations

    # Short intra-utterance repetition (2 <= len <= 3, top_count >= 2, >50%) still fails.
    stuffed_short = gate.evaluate_utterances(
        (
            "eagle eagle north",
            "eagle eagle south",
        )
    )
    assert not stuffed_short.passed
    assert "codeword_repetition" in stuffed_short.violations
