from __future__ import annotations

import json
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.cli import build_parser
from counterarc.cli import main as cli_main
from counterarc.core.channels import (
    SeatOutcome,
    StageSpec,
    TurnDecision,
)
from counterarc.core.epistemic_ir import (
    ActionCandidate,
    BeliefView,
    EpistemicSeed,
    ObservationEvent,
)
from counterarc.core.genome import (
    HarnessGenome,
    ReflectiveCase,
)
from counterarc.core.llm import ComputeBudget, LLMClient
from counterarc.core.ports import TurnContext
from counterarc.core.telemetry import AgentTelemetry
from counterarc.core.trace import EpisodeCognitiveTrace
from counterarc.optimizers.local_pareto import (
    LocalParetoBackend,
)
from counterarc.optimizers.protocol import (
    BatchEvalResult,
    CandidateRecord,
    OptimizationConfig,
    ScenarioResult,
)
from counterarc.plugins.leduc.cfr import LeducCFRSolver, _safe_fallback_probs
from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from counterarc.suite.evaluator import MatchEvaluator, ParallelMatchExecutor
from counterarc.suite.package import OpponentSpec
from counterarc.suite.registry import PluginRegistry
from tests.conftest import ToyEnv, build_toy_package


def test_ablate_cli_loo_aoi_and_grouped_shapley(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    champ_path = tmp_path / "champion.json"
    # Modify one .py slot and one .md slot so grouped Shapley has both groups.
    py_src = GEN0_GENOME.slots["leaf_evaluator.py"] + "\n# minor note\n"
    md_src = GEN0_GENOME.slots["strategic_playbook.md"] + "\n- Focus on safe margins.\n"
    champ = GEN0_GENOME.with_slots(
        {"leaf_evaluator.py": py_src, "strategic_playbook.md": md_src},
        genome_id="champ_test",
    )
    champ_path.write_text(json.dumps(champ.model_dump()), encoding="utf-8")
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

def test_bug5_actor_concurrency_budget() -> None:
    default_exec = ParallelMatchExecutor(concurrency=4)
    assert default_exec.per_match_actor_budget(4) == 1

    explicit_exec = ParallelMatchExecutor(concurrency=1, actor_concurrency=4)
    assert explicit_exec.per_match_actor_budget(1) == 4
    assert explicit_exec.per_match_actor_budget(20) == 4

    package = PluginRegistry().get("avalon")
    suite = MatchEvaluator(package, client=LLMClient(provider="stub"), concurrency=1, actor_concurrency=3)
    assert suite.actor_concurrency == 3

def test_psro_batch_groups_opponents_per_preset_and_uses_safe_world_keys() -> None:
    package = build_toy_package()
    naive = package.opponents["naive"]
    extra_opponents = {
        **package.opponents,
        "anchor_a": OpponentSpec(
            name="anchor_a", description="Anchor A", builder=naive.builder
        ),
        "anchor_b": OpponentSpec(
            name="anchor_b", description="Anchor B", builder=naive.builder
        ),
    }
    psro_package = replace(
        package,
        opponents=extra_opponents,
        psro_anchor_opponents=("naive", "anchor_a", "anchor_b"),
    )
    suite = MatchEvaluator(psro_package, seed=0)
    batch = suite.evaluate_batch(
        GEN0_GENOME,
        [{"id": 0, "talk": False}],
        mode="psro",
    )
    assert len(batch.scenarios) == 1
    metadata = batch.scenarios[0].metadata
    assert sorted(metadata["opponent_policy_ids"]) == [
        "anchor_a",
        "anchor_b",
        "naive",
    ]
    assert len(metadata["deal_ids"]) == 3
    assert all(":" not in key for key in batch.worlds)
    assert len(batch.worlds) == len(set(batch.worlds))
    for world_entry in batch.worlds.values():
        assert isinstance(world_entry, bytes)
        assert world_entry.startswith(b"SQLite format 3\x00")

class _LeakyToyEnv(ToyEnv):
    """ToyEnv with a private chain secret so PreflightVerifier emits a scorecard."""

    def epistemic_seed(self, seat_id: str) -> EpistemicSeed:
        base = super().epistemic_seed(seat_id)
        return base.model_copy(update={"fact_predicates": ("secret_role",)})

    def initial_observations(self) -> tuple[ObservationEvent, ...]:
        return tuple(
            ObservationEvent(
                event_id=f"priv_{seat}",
                step=0,
                scope="chain",
                chain=(seat,),
                kind="secret_role",
                summary=f"Private secret token FORBIDDEN_TOKEN_{seat} assigned.",
            )
            for seat in self.seat_ids
        )

def test_p0_6_match_evaluator_skips_unneeded_sqlite_exports_and_strips_scorecards(
    tmp_path: Path,
) -> None:
    base_pkg = build_toy_package()
    leaky_pkg = type(base_pkg)(
        **{
            **base_pkg.__dict__,
            "env_factory": lambda preset, seed: _LeakyToyEnv(preset, seed=seed),
        }
    )

    def _responder(_prompt: str, _sys: str | None) -> dict[str, Any]:
        return {
            "speech": "Private secret token FORBIDDEN_TOKEN_s0 assigned.",
            "action_id": "a",
        }

    client = LLMClient("stub", stub_responder=_responder)

    # 1) Without archive: export_world_snapshots defaults to False, _deal_cache holds
    # zero SQLite bytes and zero PreflightAttemptTrace.scorecard objects, yet
    # EpistemicCritic still extracts verification critique cases before stripping!
    suite_no_arch = MatchEvaluator(leaky_pkg, client=client, seed=0)
    assert suite_no_arch.export_world_snapshots is False
    batch_no_arch = suite_no_arch.evaluate_batch(
        GEN0_GENOME, [{"id": 0, "talk": True}]
    )
    assert batch_no_arch.worlds == {}
    assert any(
        case.category == "epistemic_asymmetry"
        for scenario in batch_no_arch.scenarios
        for case in scenario.reflective_cases
    )
    assert suite_no_arch.cache_size == 1
    for cached_summary in suite_no_arch._deal_cache.values():
        assert cached_summary.world_snapshots == {}
        for rot in cached_summary.deal.rotations:
            assert rot.record.worlds == {}
            for trace in rot.record.cognitive_traces.values():
                for turn in trace.speech_turns:
                    assert turn.preflight_attempts
                    for att in turn.preflight_attempts:
                        assert att.scorecard is None

    # 2) With archive: run_crossplay still exports zero world snapshots, while
    # evaluate_batch spools Paths on disk (zero raw bytes in _deal_cache) that
    # TraceArchive.write_candidate persists cleanly.
    archive = TraceArchive(tmp_path / "archive")
    suite_arch = MatchEvaluator(leaky_pkg, client=client, archive=archive, seed=0)
    suite_arch.run_crossplay(GEN0_GENOME, [{"id": 0, "talk": False}])
    for cached_summary in suite_arch._deal_cache.values():
        assert cached_summary.world_snapshots == {}

    batch_arch = suite_arch.evaluate_batch(
        GEN0_GENOME, [{"id": 1, "talk": False}]
    )
    assert batch_arch.worlds
    assert all(isinstance(val, Path) for val in batch_arch.worlds.values())
    for cached_summary in suite_arch._deal_cache.values():
        assert all(
            not isinstance(val, (bytes, bytearray))
            for val in cached_summary.world_snapshots.values()
        )
    ref = archive.write_candidate(
        GEN0_GENOME,
        generation=0,
        index=0,
        objectives={"u": 0.5},
        worlds=batch_arch.worlds,
    )
    exported_files = list((ref.directory / "worlds").glob("*.sqlite"))
    assert len(exported_files) == len(batch_arch.worlds)
    assert exported_files[0].read_bytes().startswith(b"SQLite format 3\x00")

def test_parallel_executor_preserves_order_and_isolates_sessions() -> None:
    client = LLMClient(
        "stub", stub_responder=lambda prompt, system: {"value": prompt}
    )
    executor = ParallelMatchExecutor(client=client, concurrency=4, base_seed=0)
    items = [(index, f"item-{index}") for index in range(6)]

    def evaluate(deal_index: int, item: str) -> str:
        _ = deal_index
        content, _usage = client.call_json_api(f"prompt-{item}", system_prompt="sys")
        return content

    result = executor.run(items, evaluate)
    assert len(result.results) == 6
    for index, content in enumerate(result.results):
        assert json.loads(content)["value"] == f"prompt-item-{index}"
    assert len(result.sessions) == 6
    assert all(session["usage"]["api_calls"] == 1 for session in result.sessions)
    total = result.compute_usage["total"]
    assert total["api_calls"] == 6
    assert sum(session["usage"]["total_tokens"] for session in result.sessions) == total[
        "total_tokens"
    ]
    assert client.total_usage.api_calls == 6

def test_parallel_executor_concurrency_one_and_four_match_on_tokens() -> None:
    def build(client: LLMClient, concurrency: int) -> tuple[list[str], dict[str, Any]]:
        executor = ParallelMatchExecutor(
            client=client, concurrency=concurrency, base_seed=11
        )
        items = [(index, f"item-{index}") for index in range(5)]

        def evaluate(deal_index: int, item: str) -> str:
            _ = deal_index
            content, _usage = client.call_json_api(f"prompt-{item}", system_prompt="sys")
            return content

        result = executor.run(items, evaluate)
        return list(result.results), result.compute_usage["total"]

    client_one = LLMClient("stub", stub_responder=lambda p, s: {"value": p})
    client_four = LLMClient("stub", stub_responder=lambda p, s: {"value": p})
    results_one, usage_one = build(client_one, 1)
    results_four, usage_four = build(client_four, 4)
    assert results_one == results_four
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "api_calls"):
        assert usage_one[key] == usage_four[key]

def test_llm_client_sessions_and_stages_are_thread_isolated() -> None:
    client = LLMClient("stub", stub_responder=lambda prompt, system: {"ok": True})
    barrier = threading.Barrier(4)

    def worker() -> tuple[int, int]:
        with client.session() as session:
            barrier.wait(timeout=5)
            with client.stage("speech"):
                for _ in range(2):
                    client.call_json_api("hello", system_prompt="sys")
            return session.usage.api_calls, session.usage.total_tokens

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker) for _ in range(4)]
        results = [future.result() for future in futures]
    assert all(calls == 2 for calls, _tokens in results)
    assert all(tokens > 0 for _calls, tokens in results)
    assert client.total_usage.api_calls == 8
    assert client.usage_by_stage["speech"].api_calls == 8

def test_compute_budget_tracks_calls_and_remaining_budget() -> None:
    client = LLMClient("stub")
    budget = ComputeBudget(max_tokens=10_000, max_calls=3)
    with client.session(budget) as session:
        client.call_json_api("first prompt")
        client.call_json_api("second prompt")
    assert session.usage.api_calls == 2
    assert budget.calls == 2
    assert budget.remaining_calls == 1
    assert budget.remaining_tokens is not None
    assert budget.remaining_tokens < 10_000
    payload = session.to_dict()
    assert payload["budget"]["max_calls"] == 3

def test_suite_crossplay_is_bit_identical_across_concurrency() -> None:
    from tests.conftest import build_toy_package

    package = build_toy_package()
    presets = [{"id": 0, "talk": False}, {"id": 1, "talk": False}]

    client_one = LLMClient(
        "stub", stub_responder=lambda prompt, system: {"action_id": "a"}
    )
    client_four = LLMClient(
        "stub", stub_responder=lambda prompt, system: {"action_id": "a"}
    )
    suite_one = MatchEvaluator(package, client=client_one, seed=3, concurrency=1)
    suite_four = MatchEvaluator(package, client=client_four, seed=3, concurrency=4)
    summary_one = suite_one.run_crossplay(GEN0_GENOME, presets)
    summary_four = suite_four.run_crossplay(GEN0_GENOME, presets)
    d_one = summary_one.model_dump(mode="json")
    d_four = summary_four.model_dump(mode="json")
    # Wall-clock timing naturally varies with thread pool scheduling.
    d_one.pop("wall_time_s_per_deal", None)
    d_four.pop("wall_time_s_per_deal", None)
    assert d_one == d_four
    usage_one = suite_one.last_compute_usage["total"]
    usage_four = suite_four.last_compute_usage["total"]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "api_calls"):
        assert usage_one[key] == usage_four[key]
    assert usage_one["api_calls"] > 0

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
    suite = MatchEvaluator(pkg, client=LLMClient(provider="stub"), seed=0)
    res = suite.run_exact_nash_conv(GEN0_GENOME)
    assert res["env"] == "leduc"
    assert res["infosets_evaluated"] == 288
    assert res["used_fork"] is True
    assert res["nash_conv_bb"] >= 0.0
    assert res["nash_conv_mbb"] == pytest.approx(res["nash_conv_bb"] * 1000.0, abs=0.01)

def test_deal_cache_key_separates_fidelity_flags() -> None:
    pkg = PluginRegistry().get("leduc")
    presets = pkg.default_presets(2, 0)
    suite = MatchEvaluator(
        pkg,
        client=LLMClient(provider="stub"),
        seed=0,
        use_llm_for_actions=False,
        best_of_n=1,
        group_space_mode="off",
    )
    suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert suite.cache_size == 2
    suite.use_llm_for_actions = True
    suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert suite.cache_size == 4
    suite.best_of_n = 2
    suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert suite.cache_size == 6
    suite.group_space_mode = "own"
    suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert suite.cache_size == 8

def test_race_against_incumbent_preserves_deal_index_offset_and_cache() -> None:
    pkg = PluginRegistry().get("leduc")
    presets = pkg.default_presets(8, 0)
    suite = MatchEvaluator(pkg, client=LLMClient(provider="stub"), seed=0)
    decision = suite.race_against_incumbent(
        GEN0_GENOME,
        GEN0_GENOME,
        presets,
        opponent_name="naive",
        schedule=(4, 8),
    )
    assert decision.deals_evaluated == 8
    # Full evaluation on identical presets hits 100% of cached deals
    hits_before = suite.cache_hits
    suite.run_crossplay(GEN0_GENOME, presets, opponent_name="naive")
    assert suite.cache_hits - hits_before == 8

def test_local_pareto_hooks_race_reject_and_generation_callback() -> None:
    from counterarc.core.ports import ProposalBatch
    from counterarc.league.stats import PairedRaceDecision
    from counterarc.optimizers.protocol import (
        BatchEvalResult,
    )

    class _DummyProposer:
        def __init__(self) -> None:
            self.n = 0

        def propose(
            self,
            genome: HarnessGenome,
            cases: Sequence[ReflectiveCase] = (),
            target_slots: Sequence[str] | None = None,
            generation: int = 0,
            *,
            metadata: Mapping[str, Any] | None = None,
            archive: Any | None = None,
        ) -> ProposalBatch:
            _ = (cases, generation, metadata, archive)
            self.n += 1
            slot = (target_slots or ())[0]
            return ProposalBatch(
                updates={slot: genome.slots[slot] + f"\nRule note {self.n}."}
            )

        def mark_rejected(
            self,
            genome: HarnessGenome,
            updates: Mapping[str, str],
            target_slots: Sequence[str] = (),
            *,
            reason: str = "",
            metadata: Mapping[str, Any] | None = None,
            archive: Any | None = None,
        ) -> str:
            _ = (genome, updates, target_slots, reason, metadata, archive)
            return "rej"

    eval_calls = 0
    gen_callbacks: list[int] = []

    def _eval(g: HarnessGenome, scenarios: Sequence[Any]) -> BatchEvalResult:
        nonlocal eval_calls
        eval_calls += 1
        return BatchEvalResult.from_scenarios(
            g.genome_id,
            [ScenarioResult(scenario_id=f"s{i}", score=0.5, objectives={"u": 0.5}) for i in range(len(scenarios))],
        )

    backend = LocalParetoBackend(
        _DummyProposer(),
        schema=DEFAULT_COGNITIVE_SCHEMA,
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
    from counterarc.plugins.leduc.nash_eval import extract_leduc_prefix_policy

    observed_temps: list[float] = []
    client = LLMClient(provider="stub", temperature=0.8)

    class _TempRecordingAgent:
        def __init__(self, seat: str) -> None:
            self.participant_id = seat
            self.client = client

        def initialize_epistemics(self, seed: EpistemicSeed) -> None:
            _ = seed

        def observe(self, events: Sequence[ObservationEvent]) -> None:
            _ = events

        def belief_view(self) -> BeliefView | None:
            return None

        def decide(
            self,
            stage: StageSpec,
            legal: Sequence[ActionCandidate],
            *,
            context: TurnContext | None = None,
        ) -> TurnDecision:
            _ = context
            observed_temps.append(self.client.temperature)
            return TurnDecision(actor_id=self.participant_id, stage_id=stage.stage_id, action_id=legal[0].action_id)

        def finish_match(self, outcome: SeatOutcome) -> None:
            _ = outcome

        def exported_world(self) -> Any | None:
            return None

        def cognitive_trace(self) -> EpisodeCognitiveTrace | None:
            return None

        def telemetry(self) -> AgentTelemetry | None:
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

def test_benchmark_suite_disables_observer_probe_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from canonarc.verify import ObserverInferenceProbeRule

    pkg = PluginRegistry().get("avalon")
    env = pkg.env_factory(pkg.default_presets(1, 0)[0], 0)
    client = LLMClient(provider="stub")
    monkeypatch.setattr(LLMClient, "is_stub", property(lambda _self: False))

    suite_default = MatchEvaluator(pkg, client=client, seed=0)
    agent_default = suite_default.build_agent(env, "seat_0", GEN0_GENOME, 0)
    try:
        assert agent_default.speech.probe_client is None
        assert not any(
            isinstance(rule, ObserverInferenceProbeRule)
            for rule in agent_default.speech.verification_rules
        )
    finally:
        agent_default.memory.world.close()

    suite_opt_in = MatchEvaluator(
        pkg, client=client, seed=0, enable_observer_probe=True
    )
    agent_opt_in = suite_opt_in.build_agent(env, "seat_0", GEN0_GENOME, 0)
    try:
        assert agent_opt_in.speech.probe_client is client
        assert any(
            isinstance(rule, ObserverInferenceProbeRule)
            for rule in agent_opt_in.speech.verification_rules
        )
    finally:
        agent_opt_in.memory.world.close()

def test_phase0b_early_stop_race_rejected_metadata_and_tuner_slot(tmp_path: Path) -> None:
    from counterarc.archive.store import TraceArchive
    from counterarc.cli import build_parser
    from counterarc.core.genome import ReflectiveCase
    from counterarc.league.stats import PairedRaceDecision
    from counterarc.optimizers.local_pareto import LocalParetoBackend
    from counterarc.optimizers.protocol import (
        BatchEvalResult,
        OptimizationResult,
    )

    # 1. early_stop_only does not collapse to terminal tie-break reject on 4 or 8 deals.
    pkg = PluginRegistry().get("leduc")
    presets_4 = pkg.default_presets(4, 0)
    presets_8 = pkg.default_presets(8, 0)
    suite = MatchEvaluator(pkg, client=LLMClient(provider="stub"), seed=0)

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
    proposer_calls: list[tuple[str, ...]] = []
    tuner_calls: list[int] = []

    from counterarc.core.ports import ProposalBatch

    class _FakeProposer(MetaHarnessProposer):
        def propose(
            self,
            genome: HarnessGenome | Mapping[str, Any],
            cases: Sequence[ReflectiveCase | Mapping[str, Any]] = (),
            target_slots: Sequence[str] | None = None,
            generation: int = 0,
            *,
            metadata: Mapping[str, Any] | None = None,
            archive: TraceArchive | None = None,
        ) -> ProposalBatch:
            _ = (cases, generation, metadata, archive)
            active_genome = (
                genome
                if isinstance(genome, HarnessGenome)
                else HarnessGenome.model_validate(genome)
            )
            slots = tuple(target_slots or ())
            proposer_calls.append(slots)
            if len(proposer_calls) == 1 and slots:
                return ProposalBatch(
                    updates={
                        slots[0]: active_genome.slots[slots[0]] + "\n# camouflage"
                    }
                )
            return ProposalBatch(updates={})

    proposer = _FakeProposer(schema=DEFAULT_COGNITIVE_SCHEMA)

    def _tuner_fn(
        parent_genome: HarnessGenome, _slots: Sequence[str], _gen: int
    ) -> HarnessGenome:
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
        schema=DEFAULT_COGNITIVE_SCHEMA,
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

    def _eval(g: HarnessGenome, scenarios: Sequence[Any]) -> BatchEvalResult:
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


def test_race_against_incumbent_then_evaluate_batch_preserves_world_snapshots(
    tmp_path: Path,
) -> None:
    archive = TraceArchive(tmp_path / "archive")
    suite = MatchEvaluator(
        build_toy_package(),
        client=LLMClient(provider="stub"),
        archive=archive,
        seed=7,
    )
    assert suite.export_world_snapshots is False
    presets = suite.default_presets(4, seed=7)
    candidate = GEN0_GENOME.with_slots(
        {"strategic_playbook.md": GEN0_GENOME.slots["strategic_playbook.md"] + "\nRace test."},
        genome_id="raced-cand",
    )

    decision = suite.race_against_incumbent(
        candidate,
        GEN0_GENOME,
        presets,
        schedule=(2, 4),
    )
    assert decision.deals_evaluated >= 2

    batch = suite.evaluate_batch(candidate, presets)
    assert batch.worlds, "evaluate_batch must retain world snapshots after race_against_incumbent"
    for snap in batch.worlds.values():
        if isinstance(snap, Path):
            assert snap.exists() and snap.stat().st_size > 0
        else:
            assert isinstance(snap, bytes) and len(snap) > 0


def test_welfare_diplomacy_counterarc_opponent_does_not_require_llm() -> None:
    from counterarc.plugins.welfare_diplomacy.package import PACKAGE as WD_PACKAGE

    assert WD_PACKAGE.opponents["counterarc"].requires_llm is False
