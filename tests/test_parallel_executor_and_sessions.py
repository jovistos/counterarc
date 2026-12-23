from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

from counterarc.core.genome_schema import GEN0_GENOME
from counterarc.core.llm import ComputeBudget, LLMClient
from counterarc.suite.executor import ParallelMatchExecutor
from counterarc.suite.harness import BenchmarkSuite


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
    def build(client: LLMClient, concurrency: int) -> tuple[list[str], dict]:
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
    from conftest import build_toy_package

    package = build_toy_package()
    presets = [{"id": 0, "talk": False}, {"id": 1, "talk": False}]

    client_one = LLMClient(
        "stub", stub_responder=lambda prompt, system: {"action_id": "a"}
    )
    client_four = LLMClient(
        "stub", stub_responder=lambda prompt, system: {"action_id": "a"}
    )
    suite_one = BenchmarkSuite(package, client=client_one, seed=3, concurrency=1)
    suite_four = BenchmarkSuite(package, client=client_four, seed=3, concurrency=4)
    summary_one = suite_one.run_crossplay(GEN0_GENOME, presets)
    summary_four = suite_four.run_crossplay(GEN0_GENOME, presets)
    d_one = summary_one.as_dict()
    d_four = summary_four.as_dict()
    # Wall-clock timing naturally varies with thread pool scheduling.
    d_one.pop("wall_time_s_per_deal", None)
    d_four.pop("wall_time_s_per_deal", None)
    assert d_one == d_four
    usage_one = suite_one.last_compute_usage["total"]
    usage_four = suite_four.last_compute_usage["total"]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "api_calls"):
        assert usage_one[key] == usage_four[key]
    assert usage_one["api_calls"] > 0
