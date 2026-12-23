"""Deterministic parallel deal execution with per-deal inference sessions (P3a).

A batch of ``(deal_index, preset)`` evaluations is executed inline when
``concurrency == 1`` and on a thread pool otherwise.  Every deal gets an
isolated ``InferenceSession`` and ``ComputeBudget``; the shared client's
aggregate usage is lock-protected.  Results are reassembled in exact input
order and per-deal seeds depend only on ``(base_seed, deal_index)``, so
``concurrency=1`` and ``concurrency=N`` produce bit-identical offline output.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypeVar

from counterarc.core.llm import ComputeBudget, LLMClient

T = TypeVar("T")


@dataclass(frozen=True)
class ParallelBatchResult:
    """Ordered results plus exact per-deal and aggregate compute telemetry."""

    results: tuple[Any, ...]
    sessions: tuple[dict[str, Any], ...]
    compute_usage: dict[str, Any]


def _sum_session_usage(sessions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "api_calls": 0,
        "latency_ms": 0.0,
    }
    for session in sessions:
        usage = dict(session.get("usage", {}))
        totals["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
        totals["completion_tokens"] += int(usage.get("completion_tokens", 0))
        totals["total_tokens"] += int(usage.get("total_tokens", 0))
        totals["api_calls"] += int(usage.get("api_calls", 0))
        totals["latency_ms"] = round(
            float(totals["latency_ms"]) + float(usage.get("latency_ms", 0.0)), 3
        )
    return totals


class ParallelMatchExecutor:
    """Runs per-deal callables with isolated sessions and deterministic order."""

    def __init__(
        self,
        *,
        client: LLMClient | None = None,
        concurrency: int = 1,
        actor_concurrency: int | None = None,
        base_seed: int = 0,
        max_tokens_per_deal: int | None = None,
        max_calls_per_deal: int | None = None,
    ) -> None:
        self.client = client
        self.concurrency = max(1, int(concurrency))
        self.actor_concurrency = (
            max(1, int(actor_concurrency))
            if actor_concurrency is not None
            else None
        )
        self.base_seed = int(base_seed)
        self.max_tokens_per_deal = max_tokens_per_deal
        self.max_calls_per_deal = max_calls_per_deal

    def deal_seed(self, deal_index: int) -> int:
        return self.base_seed * 100_003 + int(deal_index) * 997

    def per_match_actor_budget(self, num_deals: int) -> int:
        """Concurrency budget usable for simultaneous-stage actor decide()."""
        if self.actor_concurrency is not None:
            return self.actor_concurrency
        deals = max(1, int(num_deals))
        if self.concurrency <= deals:
            return 1
        return max(1, self.concurrency // deals)

    def _run_one(
        self,
        deal_index: int,
        item: Any,
        evaluate: Callable[[int, Any], T],
    ) -> tuple[T, dict[str, Any]]:
        budget = ComputeBudget(
            max_tokens=self.max_tokens_per_deal,
            max_calls=self.max_calls_per_deal,
        )
        if self.client is None:
            value = evaluate(deal_index, item)
            return value, {"usage": budget.to_dict(), "budget": budget.to_dict()}
        with self.client.session(budget) as session:
            value = evaluate(deal_index, item)
        return value, session.to_dict()

    def run(
        self,
        items: Sequence[tuple[int, Any]],
        evaluate: Callable[[int, Any], T],
    ) -> ParallelBatchResult:
        clean = tuple(items)
        if not clean:
            return ParallelBatchResult(results=(), sessions=(), compute_usage={})
        if self.concurrency <= 1 or len(clean) <= 1:
            pairs = [
                self._run_one(deal_index, item, evaluate)
                for deal_index, item in clean
            ]
        else:
            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                futures = [
                    pool.submit(self._run_one, deal_index, item, evaluate)
                    for deal_index, item in clean
                ]
                pairs = [future.result() for future in futures]
        results = tuple(pair[0] for pair in pairs)
        sessions = tuple(pair[1] for pair in pairs)
        compute_usage = {
            "total": _sum_session_usage(sessions),
            "deals": len(sessions),
            "concurrency": self.concurrency,
            "sessions": list(sessions),
            "max_tokens_per_deal": self.max_tokens_per_deal,
            "max_calls_per_deal": self.max_calls_per_deal,
        }
        return ParallelBatchResult(
            results=results,
            sessions=sessions,
            compute_usage=compute_usage,
        )


__all__ = ["ParallelBatchResult", "ParallelMatchExecutor"]
