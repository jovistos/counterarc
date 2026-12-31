"""Deterministic parallel deal execution and critique-before-eviction evaluation.

Combines :class:`ParallelMatchExecutor` (per-deal isolated ``InferenceSession``
with exact input-order reassembly) and :class:`MatchEvaluator`, which wires
participant construction, CRN paired racing, PSRO, ablation, exact NashConv,
and exploitability while running :class:`EpistemicCritic` and
:class:`PayloadHarvester` *before* closing and evicting live ``canonarc.World``
objects into a thread-safe bounded LRU :class:`DealSummary` cache.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

from canonarc import World

from counterarc.archive.rung0_gate import Rung0BehavioralGate
from counterarc.core.config import compute_deal_seed
from counterarc.core.epistemic_ir import GroupSpaceMode, normalize_group_space_mode
from counterarc.core.genome import (
    GenomeSchema,
    HarnessGenome,
    ReflectiveCase,
    canonical_genome_hash,
)
from counterarc.core.llm import ComputeBudget, LLMClient
from counterarc.core.ports import EmbedderAwareEnv, EpisodeEnv, EpistemicParticipant
from counterarc.core.topology import SeatId
from counterarc.core.trace import EpisodeCognitiveTrace
from counterarc.critic.postmortem import EpistemicCritic
from counterarc.league.anti_cipher import FrozenListenerGate
from counterarc.league.metagame import MetaGameLeague
from counterarc.league.regret import (
    RegretReport,
    Rung0CheckFn,
    UnilateralRegretEvaluator,
)
from counterarc.league.rotation import ModeRotationDesign, RotationMode
from counterarc.league.runner import (
    DealEvaluationResult,
    DuplicateMatchRunner,
    EvaluationSummary,
    RotationGameRecord,
)
from counterarc.league.stats import (
    PairedComparisonReport,
    PairedRaceDecision,
    compare_deal_outcomes,
    evaluate_paired_race,
)
from counterarc.league.tier_b_probe import run_anti_cipher_tier_b as _run_tier_b_probe
from counterarc.optimizers.protocol import BatchEvalResult
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME

from .ablation import SlotAblationRunner
from .harvester import HarvestedPayloads, PayloadHarvester
from .package import EnvironmentPackage, OpponentBuildContext
from .psro import PSROCoordinator

T = TypeVar("T")

DealCacheKey = tuple[
    str, str, str, int, bool, int, str, bool, str, float, str
]


@runtime_checkable
class _ArchiveWithRootAndBank(Protocol):
    root: Path

    def read_payload_bank(self) -> dict[str, list[dict[str, Any]]]: ...


@dataclass(frozen=True)
class ParallelBatchResult:
    """Ordered results plus exact per-deal and aggregate compute telemetry."""

    results: tuple[Any, ...]
    sessions: tuple[dict[str, Any], ...]
    compute_usage: dict[str, Any]


def sum_session_usage(sessions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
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


def merge_compute_usages(
    usages: Sequence[Mapping[str, Any]],
    *,
    concurrency: int = 1,
) -> dict[str, Any]:
    totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "api_calls": 0,
        "latency_ms": 0.0,
    }
    sessions: list[dict[str, Any]] = []
    deals = 0
    for usage in usages:
        total = dict(usage.get("total", {}))
        totals["prompt_tokens"] += int(total.get("prompt_tokens", 0))
        totals["completion_tokens"] += int(total.get("completion_tokens", 0))
        totals["total_tokens"] += int(total.get("total_tokens", 0))
        totals["api_calls"] += int(total.get("api_calls", 0))
        totals["latency_ms"] = round(
            float(totals["latency_ms"]) + float(total.get("latency_ms", 0.0)), 3
        )
        sessions.extend(list(usage.get("sessions", [])))
        deals += int(usage.get("deals", 0))
    return {
        "total": totals,
        "deals": deals,
        "concurrency": int(concurrency),
        "sessions": sessions,
    }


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
        return compute_deal_seed(self.base_seed, deal_index)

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
            "total": sum_session_usage(sessions),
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


@dataclass(frozen=True)
class DealSummary:
    """Cached deal outcome with pre-computed critique cases and harvested OPE data."""

    deal: DealEvaluationResult
    critique_cases: tuple[ReflectiveCase, ...]
    harvested: HarvestedPayloads
    world_snapshots: Mapping[str, bytes | Path]
    snapshots_exported: bool = False


def _export_and_close_world(
    world: Any,
    *,
    export_bytes: bool,
    target_path: Path | None = None,
) -> bytes | Path | None:
    if not isinstance(world, World):
        return None
    snapshot: bytes | Path | None = None
    try:
        if export_bytes:
            timeline = world.timeline("main")
            head_step = int(timeline.info().head_step)
            if target_path is not None:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                timeline.export_snapshot(target_path, at_step=head_step)
                snapshot = target_path
            else:
                with tempfile.TemporaryDirectory(prefix="counterarc_snap_") as tmpdir:
                    target = Path(tmpdir) / "world.sqlite"
                    timeline.export_snapshot(target, at_step=head_step)
                    snapshot = target.read_bytes()
    finally:
        world.close()
    return snapshot


def _strip_trace_scorecards(traces: Mapping[str, Any]) -> dict[str, Any] | None:
    changed = False
    cleaned: dict[str, Any] = {}
    for seat, trace in traces.items():
        if not isinstance(trace, EpisodeCognitiveTrace) or not trace.speech_turns:
            cleaned[seat] = trace
            continue
        turns_changed = False
        new_turns = []
        for turn in trace.speech_turns:
            if any(att.scorecard is not None for att in turn.preflight_attempts):
                new_attempts = tuple(
                    att.model_copy(update={"scorecard": None})
                    if att.scorecard is not None
                    else att
                    for att in turn.preflight_attempts
                )
                new_turns.append(
                    turn.model_copy(update={"preflight_attempts": new_attempts})
                )
                turns_changed = True
            else:
                new_turns.append(turn)
        if turns_changed:
            cleaned[seat] = trace.model_copy(
                update={"speech_turns": tuple(new_turns)}
            )
            changed = True
        else:
            cleaned[seat] = trace
    return cleaned if changed else None


def _strip_worlds(deal: DealEvaluationResult) -> DealEvaluationResult:
    cleaned_rotations: list[RotationGameRecord] = []
    for rot in deal.rotations:
        updates: dict[str, Any] = {}
        if rot.record.worlds:
            updates["worlds"] = {}
        if rot.record.cognitive_traces:
            stripped_traces = _strip_trace_scorecards(rot.record.cognitive_traces)
            if stripped_traces is not None:
                updates["cognitive_traces"] = stripped_traces
        if updates:
            stripped_record = rot.record.model_copy(update=updates)
            cleaned_rotations.append(
                rot.model_copy(update={"record": stripped_record})
            )
        else:
            cleaned_rotations.append(rot)
    return deal.model_copy(update={"rotations": tuple(cleaned_rotations)})


@runtime_checkable
class _IdentifiableEmbedder(Protocol):
    embedder_id: str


def _embedder_cache_key(embedder: Any | None) -> str:
    if embedder is None:
        return "none"
    if isinstance(embedder, _IdentifiableEmbedder) and str(embedder.embedder_id).strip():
        return str(embedder.embedder_id).strip()
    return type(embedder).__qualname__


class MatchEvaluator:
    """Thread-safe deal evaluator, LRU cache, and environment-agnostic suite runner."""

    def __init__(
        self,
        package: EnvironmentPackage,
        *,
        client: LLMClient | None = None,
        embedder: Any | None = None,
        seed: int = 0,
        concurrency: int = 1,
        actor_concurrency: int | None = None,
        best_of_n: int = 1,
        group_space_mode: str | bool | None = None,
        enable_claim_updates: bool = True,
        use_llm_for_actions: bool = True,
        enable_observer_probe: bool = False,
        archive: Any | None = None,
        critic: EpistemicCritic | None = None,
        harvester: PayloadHarvester | None = None,
        league: MetaGameLeague | None = None,
        schema: GenomeSchema = DEFAULT_COGNITIVE_SCHEMA,
        anti_cipher_gate: FrozenListenerGate | None = None,
        max_stages: int = 2_000,
        cost_objective: bool = False,
        frontier_mix_tau: float = 0.0,
        max_cache_entries: int = 512,
        export_world_snapshots: bool = False,
        snapshot_dir: Path | None = None,
    ) -> None:
        self.package = package
        self.client = client or LLMClient(provider="stub")
        self.embedder = embedder
        self.seed = int(seed)
        self.concurrency = max(1, int(concurrency))
        self.actor_concurrency = (
            max(1, int(actor_concurrency))
            if actor_concurrency is not None
            else None
        )
        self.best_of_n = max(1, int(best_of_n))
        self.group_space_mode: GroupSpaceMode = normalize_group_space_mode(
            group_space_mode
            if group_space_mode is not None
            else package.default_group_space_mode
        )
        self.enable_claim_updates = bool(enable_claim_updates)
        self.use_llm_for_actions = bool(use_llm_for_actions)
        self.enable_observer_probe = bool(enable_observer_probe)
        self.archive = archive
        self.schema = schema
        self.critic = critic or EpistemicCritic(schema=schema)
        self.harvester = harvester or PayloadHarvester(schema=schema)
        self.anti_cipher_gate = anti_cipher_gate or FrozenListenerGate()
        self.max_stages = int(max_stages)
        self.cost_objective = bool(cost_objective)
        self.frontier_mix_tau = max(0.0, float(frontier_mix_tau))
        self.max_cache_entries = max(1, int(max_cache_entries))
        self.export_world_snapshots = bool(export_world_snapshots)
        resolved_snap = snapshot_dir
        if (
            resolved_snap is None
            and isinstance(archive, _ArchiveWithRootAndBank)
        ):
            resolved_snap = Path(archive.root) / ".world_snapshots"
        self.snapshot_dir: Path | None = (
            Path(resolved_snap) if resolved_snap is not None else None
        )
        self.psro = PSROCoordinator(
            package,
            seed=self.seed,
            concurrency=self.concurrency,
            archive=archive,
            league=league,
        )
        self.ablation = SlotAblationRunner(schema=self.schema)
        self.last_compute_usage: dict[str, Any] = {}
        self.last_evaluation: EvaluationSummary | None = None
        self._cache_lock = threading.Lock()
        self._deal_cache: OrderedDict[DealCacheKey, DealSummary] = OrderedDict()
        self._deal_cache_hits: int = 0

    @property
    def league(self) -> MetaGameLeague | None:
        return self.psro.league

    @league.setter
    def league(self, value: MetaGameLeague | None) -> None:
        self.psro.league = value

    @property
    def cache_hits(self) -> int:
        with self._cache_lock:
            return self._deal_cache_hits

    @property
    def cache_size(self) -> int:
        with self._cache_lock:
            return len(self._deal_cache)

    def _cache_get(self, key: DealCacheKey) -> DealSummary | None:
        with self._cache_lock:
            entry = self._deal_cache.get(key)
            if entry is not None:
                self._deal_cache.move_to_end(key)
                self._deal_cache_hits += 1
            return entry

    def _cache_put(self, key: DealCacheKey, summary: DealSummary) -> None:
        cached_summary = summary
        if summary.world_snapshots and any(
            isinstance(val, (bytes, bytearray))
            for val in summary.world_snapshots.values()
        ):
            path_only = {
                k: v
                for k, v in summary.world_snapshots.items()
                if isinstance(v, Path)
            }
            cached_summary = replace(summary, world_snapshots=path_only)
        with self._cache_lock:
            self._deal_cache[key] = cached_summary
            self._deal_cache.move_to_end(key)
            while len(self._deal_cache) > self.max_cache_entries:
                self._deal_cache.popitem(last=False)

    # -- Participant construction & presets -----------------------------
    def build_agent(
        self,
        env: EpisodeEnv,
        seat: SeatId,
        genome: HarnessGenome,
        seed: int,
    ) -> CounterArcAgent:
        epistemic_seed = env.epistemic_seed(seat)
        probe_client = (
            self.client
            if (self.enable_observer_probe and not self.client.is_stub)
            else None
        )
        return CounterArcAgent(
            str(seat),
            genome=genome,
            client=self.client,
            probe_client=probe_client,
            embedder=self.embedder,
            seat_ids=env.participants(),
            fact_predicates=epistemic_seed.fact_predicates,
            best_of_n=self.best_of_n,
            group_space_mode=self.group_space_mode,
            enable_claim_updates=self.enable_claim_updates,
            use_llm_for_actions=self.use_llm_for_actions,
            frontier_mix_tau=self.frontier_mix_tau,
            mix_seed=int(seed),
        )

    def _agent_from_context(
        self,
        env: EpisodeEnv,
        seat: SeatId,
        context: OpponentBuildContext,
    ) -> EpistemicParticipant:
        return self.build_agent(env, seat, context.genome or GEN0_GENOME, context.seed)

    def _opponent_context(
        self,
        *,
        seed: int,
        genome: HarnessGenome | None = None,
    ) -> OpponentBuildContext:
        return OpponentBuildContext(
            seed=int(seed),
            client=self.client,
            embedder=self.embedder,
            genome=genome,
            group_space_mode=self.group_space_mode,
            best_of_n=self.best_of_n,
            use_llm_for_actions=self.use_llm_for_actions,
            participant_factory=self._agent_from_context,
            metadata={"environment": self.package.name},
        )

    def _build_opponent(
        self,
        env: EpisodeEnv,
        seat: SeatId,
        policy_id: str,
        seed: int,
    ) -> EpistemicParticipant:
        spec = self.package.opponents.get(policy_id)
        if spec is not None:
            return spec.builder(
                env,
                seat,
                self._opponent_context(seed=seed, genome=None),
            )
        genome = self.psro.resolve_policy_genome(policy_id)
        if genome is not None:
            return self.build_agent(env, seat, genome, seed)
        raise KeyError(
            f"unknown opponent policy {policy_id!r} for environment {self.package.name!r}"
        )

    def _participant_builder(
        self,
        candidate_genome: HarnessGenome,
        *,
        opponent_genome: HarnessGenome | None = None,
        candidate_policy_name: str | None = None,
    ) -> Callable[[EpisodeEnv, Any, int], EpistemicParticipant]:
        def build(env: EpisodeEnv, assignment: Any, seed: int) -> EpistemicParticipant:
            if assignment.owner == "candidate":
                if candidate_policy_name is not None:
                    return self._build_opponent(
                        env, assignment.seat_id, candidate_policy_name, seed
                    )
                return self.build_agent(
                    env, assignment.seat_id, candidate_genome, seed
                )
            if opponent_genome is not None:
                return self.build_agent(
                    env, assignment.seat_id, opponent_genome, seed
                )
            return self._build_opponent(
                env, assignment.seat_id, assignment.policy_id, seed
            )

        return build

    @staticmethod
    def _counter_provider(agent: EpistemicParticipant) -> Mapping[str, int]:
        if isinstance(agent, CounterArcAgent):
            return {
                **agent.telemetry().as_counter_dict(),
                "facade_reversals_detected": len(agent.memory.facade_reversals),
            }
        return {}

    def effective_target_slots(
        self,
        presets: Sequence[Mapping[str, Any]],
        requested_slots: Sequence[str] | None = None,
    ) -> tuple[str, ...]:
        communication = bool(self.package.supports_communication(presets))
        requested = tuple(str(slot) for slot in (requested_slots or ()))
        return self.schema.target_slots(
            requested=requested if requested else None,
            communication_enabled=communication,
        )

    def load_presets(
        self,
        name: str,
        count: int | None = None,
        seed: int | None = None,
    ) -> list[dict[str, Any]]:
        return self.package.load_presets(
            str(name), count, self.seed if seed is None else int(seed)
        )

    def default_presets(
        self,
        count: int = 1,
        seed: int | None = None,
    ) -> list[dict[str, Any]]:
        return self.package.default_presets(
            int(count), self.seed if seed is None else int(seed)
        )

    # -- Critique-before-eviction deal evaluation -----------------------
    def _summarize_and_evict(
        self,
        deal: DealEvaluationResult,
        *,
        export_snapshots: bool | None = None,
        cache_digest: str = "",
    ) -> DealSummary:
        """Runs EpistemicCritic + PayloadHarvester, then closes Worlds and strips scorecards."""
        cases: list[ReflectiveCase] = []
        snapshots: dict[str, bytes | Path] = {}
        first = True
        opponent_id = str(deal.opponent_policy_id or "opponent")
        should_export = (
            self.export_world_snapshots
            if export_snapshots is None
            else bool(export_snapshots)
        )

        for rotation in deal.rotations:
            for seat in rotation.candidate_seats:
                world = rotation.record.worlds.get(seat)
                if world is None:
                    continue
                trace = rotation.record.cognitive_traces.get(seat)
                outcome = rotation.record.seat_outcomes.get(seat)
                rules = self.package.diagnostic_rules if first else ()
                report = self.critic.critique_episode(
                    world,
                    focal_id=seat,
                    cognitive_trace=trace,
                    outcome=outcome,
                    ground_truth_labels=(
                        dict(rotation.record.ground_truth_labels)
                        if rotation.record.ground_truth_labels
                        else None
                    ),
                    hindsight_target=rotation.record.hindsight_target,
                    diagnostic_rules=rules,
                    diagnostic_context=deal,
                )
                first = False
                cases.extend(report.cases)
                world_key = (
                    f"{opponent_id}_{deal.deal_id}_rot{rotation.rotation_index}_{seat}"
                ).replace(":", "_")
                target_path = (
                    self.snapshot_dir
                    / f"{cache_digest}_{world_key}.sqlite".lstrip("_")
                    if (should_export and self.snapshot_dir is not None)
                    else None
                )
                snap = _export_and_close_world(
                    world,
                    export_bytes=should_export,
                    target_path=target_path,
                )
                if snap is not None:
                    snapshots[world_key] = snap
            for seat, world in rotation.record.worlds.items():
                if seat not in rotation.candidate_seats and isinstance(world, World):
                    world.close()

        harvested = self.harvester.harvest_deal(deal)
        stripped = _strip_worlds(deal)
        return DealSummary(
            deal=stripped,
            critique_cases=tuple(cases),
            harvested=harvested,
            world_snapshots=snapshots,
            snapshots_exported=should_export,
        )

    def evaluate_deals(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        participant_builder: Callable[[EpisodeEnv, Any, int], EpistemicParticipant] | None = None,
        counter_provider: Callable[[EpistemicParticipant], Mapping[str, int]] | None = None,
        opponent_name: str | None = None,
        opponent_policy_id: str | None = None,
        opponent_genome: HarnessGenome | None = None,
        candidate_policy_id: str = "candidate",
        candidate_policy_name: str | None = None,
        deal_index_offset: int = 0,
        rotation_mode: RotationMode = "auto",
        export_world_snapshots: bool | None = None,
    ) -> tuple[tuple[DealSummary, ...], EvaluationSummary, dict[str, Any]]:
        clean_presets = tuple(dict(preset) for preset in presets)
        if not clean_presets:
            raise ValueError("presets must be non-empty")

        if opponent_policy_id is None:
            if opponent_name is not None:
                opponent_policy_id = str(opponent_name)
            elif opponent_genome is not None:
                opponent_policy_id = opponent_genome.genome_id
            else:
                opponent_policy_id = self.package.default_opponent
        effective_candidate_policy_id = (
            str(candidate_policy_name)
            if candidate_policy_name is not None and candidate_policy_id == "candidate"
            else str(candidate_policy_id)
        )
        effective_builder = participant_builder or self._participant_builder(
            genome,
            opponent_genome=opponent_genome,
            candidate_policy_name=candidate_policy_name,
        )
        effective_counters = counter_provider or self._counter_provider
        if (
            self.snapshot_dir is None
            and isinstance(self.archive, _ArchiveWithRootAndBank)
        ):
            self.snapshot_dir = Path(self.archive.root) / ".world_snapshots"

        def env_factory(preset: Mapping[str, Any], seed: int) -> EpisodeEnv:
            effective_preset = (
                {**preset, "group_space_mode": self.group_space_mode}
                if (self.group_space_mode != "off" and "group_space_mode" not in preset)
                else preset
            )
            env = self.package.env_factory(effective_preset, seed)
            if self.embedder is not None and isinstance(env, EmbedderAwareEnv):
                env.bind_embedder(self.embedder)
            return env

        executor = ParallelMatchExecutor(
            client=self.client,
            concurrency=self.concurrency,
            actor_concurrency=self.actor_concurrency,
            base_seed=self.seed,
        )
        rotation_design = (
            None if rotation_mode == "auto" else ModeRotationDesign(mode=rotation_mode)
        )
        runner = DuplicateMatchRunner(
            env_factory=env_factory,
            participant_builder=effective_builder,
            rotation_design=rotation_design,
            anti_cipher_gate=self.anti_cipher_gate,
            counter_provider=effective_counters,
            base_seed=self.seed,
            max_stages=self.max_stages,
            max_parallel_actors=executor.per_match_actor_budget(len(clean_presets)),
        )

        genome_hash = (
            f"policy:{candidate_policy_name}"
            if candidate_policy_name is not None
            else canonical_genome_hash(genome)
        )
        opp_cache_id = (
            f"genome:{canonical_genome_hash(opponent_genome)}"
            if opponent_genome is not None
            else str(opponent_policy_id)
        )
        embedder_cache_id = _embedder_cache_key(self.embedder)

        effective_export_snapshots = (
            self.export_world_snapshots
            if export_world_snapshots is None
            else bool(export_world_snapshots)
        )

        def evaluate_one(deal_index: int, preset: Mapping[str, Any]) -> DealSummary:
            effective_index = int(deal_index_offset) + int(deal_index)
            preset_digest = hashlib.sha256(
                json.dumps(dict(preset), sort_keys=True, default=str).encode()
            ).hexdigest()[:16]
            cache_key: DealCacheKey = (
                genome_hash,
                opp_cache_id,
                preset_digest,
                int(runner.deal_seed(effective_index)),
                bool(self.use_llm_for_actions),
                int(self.best_of_n),
                str(self.group_space_mode),
                bool(self.enable_claim_updates),
                embedder_cache_id,
                float(self.frontier_mix_tau),
                str(rotation_mode),
            )
            cached = self._cache_get(cache_key)
            if cached is not None and (
                not effective_export_snapshots
                or cached.snapshots_exported
                or bool(cached.world_snapshots)
            ):
                return cached
            raw_deal = runner.run_deal(
                preset,
                deal_id=f"deal_{effective_index:04d}",
                deal_index=effective_index,
                candidate_policy_id=effective_candidate_policy_id,
                opponent_policy_id=opponent_policy_id,
            )
            summary_obj = self._summarize_and_evict(
                raw_deal,
                export_snapshots=effective_export_snapshots,
                cache_digest=hashlib.sha256(
                    repr(cache_key).encode("utf-8")
                ).hexdigest()[:12],
            )
            self._cache_put(cache_key, summary_obj)
            return summary_obj

        t0 = time.perf_counter()
        batch = executor.run(tuple(enumerate(clean_presets)), evaluate_one)
        elapsed_s = max(0.0, time.perf_counter() - t0)
        deal_summaries: tuple[DealSummary, ...] = tuple(batch.results)
        deals = tuple(item.deal for item in deal_summaries)
        total_tokens = int(
            dict(batch.compute_usage.get("total", {})).get("total_tokens", 0)
        )
        n_deals = max(1, len(deals))
        tokens_per_deal = total_tokens / float(n_deals)
        wall_time_s_per_deal = elapsed_s / float(n_deals)
        usage = dict(batch.compute_usage)
        usage["tokens_per_deal"] = round(tokens_per_deal, 3)
        usage["wall_time_s_per_deal"] = round(wall_time_s_per_deal, 6)
        summary = EvaluationSummary.from_deals(deals).with_cost_metrics(
            tokens_per_deal=tokens_per_deal,
            wall_time_s_per_deal=wall_time_s_per_deal,
        )
        self.last_compute_usage = usage
        self.last_evaluation = summary
        return deal_summaries, summary, usage

    # -- High-level suite operations ------------------------------------
    def run_crossplay(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        opponent_name: str | None = None,
        opponent_genome: HarnessGenome | None = None,
        rotation_mode: RotationMode = "auto",
        candidate_policy_name: str | None = None,
    ) -> EvaluationSummary:
        _summaries, summary, _usage = self.evaluate_deals(
            genome,
            presets,
            opponent_name=opponent_name,
            opponent_genome=opponent_genome,
            rotation_mode=rotation_mode,
            candidate_policy_name=candidate_policy_name,
        )
        return summary

    def compare_genomes(
        self,
        genome_a: HarnessGenome,
        genome_b: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        opponent_name: str | None = None,
        opponent_genome: HarnessGenome | None = None,
    ) -> PairedComparisonReport:
        sums_a, _s_a, _u_a = self.evaluate_deals(
            genome_a, presets, opponent_name=opponent_name, opponent_genome=opponent_genome
        )
        sums_b, _s_b, _u_b = self.evaluate_deals(
            genome_b, presets, opponent_name=opponent_name, opponent_genome=opponent_genome
        )
        utils_a = [float(item.deal.candidate.mean_normalized_utility) for item in sums_a]
        utils_b = [float(item.deal.candidate.mean_normalized_utility) for item in sums_b]
        wins_a = [float(item.deal.candidate.win_rate) for item in sums_a]
        wins_b = [float(item.deal.candidate.win_rate) for item in sums_b]
        return compare_deal_outcomes(utils_a, utils_b, wins_a, wins_b, seed=self.seed)

    def race_against_incumbent(
        self,
        candidate: HarnessGenome,
        incumbent: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        opponent_name: str | None = None,
        opponent_genome: HarnessGenome | None = None,
        schedule: Sequence[int] = (4, 8, 16),
        alpha: float = 0.05,
        min_effect: float = 0.0,
        early_stop_only: bool = False,
    ) -> PairedRaceDecision:
        clean_presets = tuple(dict(p) for p in presets)
        if not clean_presets:
            raise ValueError("presets must be non-empty")
        if early_stop_only:
            eval_stages = sorted(
                {max(1, int(m)) for m in schedule if 1 <= int(m) < len(clean_presets)}
            )
            if not eval_stages:
                return PairedRaceDecision(
                    status="continue",
                    deals_evaluated=0,
                    stage=0,
                    mean_delta=0.0,
                    lcb=-2.0,
                    ucb=2.0,
                    radius=2.0,
                    min_effect=float(min_effect),
                )
            stat_stages = [*eval_stages, len(clean_presets)]
        else:
            eval_stages = sorted(
                {max(1, min(len(clean_presets), int(m))) for m in schedule}
            ) or [len(clean_presets)]
            stat_stages = eval_stages
        cand_utils: list[float] = []
        inc_utils: list[float] = []
        evaluated = 0
        decision: PairedRaceDecision | None = None
        for m in eval_stages:
            if m <= evaluated:
                continue
            chunk = clean_presets[evaluated:m]
            c_sums, _cs, _cu = self.evaluate_deals(
                candidate,
                chunk,
                opponent_name=opponent_name,
                opponent_genome=opponent_genome,
                deal_index_offset=evaluated,
            )
            i_sums, _is, _iu = self.evaluate_deals(
                incumbent,
                chunk,
                opponent_name=opponent_name,
                opponent_genome=opponent_genome,
                deal_index_offset=evaluated,
            )
            cand_utils.extend(
                float(item.deal.candidate.mean_normalized_utility) for item in c_sums
            )
            inc_utils.extend(
                float(item.deal.candidate.mean_normalized_utility) for item in i_sums
            )
            evaluated = m
            deltas = [a - b for a, b in zip(cand_utils, inc_utils, strict=True)]
            decision = evaluate_paired_race(
                deltas,
                schedule=stat_stages,
                alpha=alpha,
                min_effect=min_effect,
                seed=self.seed,
            )
            if decision.status in {"accept", "reject"}:
                return decision
        assert decision is not None
        return decision

    def run_anti_cipher_tier_b(
        self,
        deals: Sequence[DealEvaluationResult],
        *,
        genome: HarnessGenome | None = None,
        max_kl_divergence: float = 0.35,
        listener_posterior_fn: Callable[[str], Mapping[str, float]] | None = None,
        teammate_posteriors: Sequence[Mapping[str, float]] = (),
        listener_posteriors: Sequence[Mapping[str, float]] = (),
        probe_client: LLMClient | None = None,
        max_probe_samples: int = 8,
    ) -> dict[str, Any]:
        verdict = _run_tier_b_probe(
            deals,
            gate=self.anti_cipher_gate,
            genome=genome,
            schema=self.schema,
            max_kl_divergence=max_kl_divergence,
            listener_posterior_fn=listener_posterior_fn,
            teammate_posteriors=teammate_posteriors,
            listener_posteriors=listener_posteriors,
            probe_client=probe_client,
            default_client=self.client,
            max_probe_samples=max_probe_samples,
        )
        return verdict.model_dump()

    def run_exact_nash_conv(
        self,
        genome: HarnessGenome,
        *,
        small_blind: int = 1,
        big_blind: int = 2,
        raise_amount: int = 2,
        allowed_raise_num: int = 2,
    ) -> dict[str, Any]:
        if self.package.exact_nash_conv is None:
            raise ValueError(
                f"environment {self.package.name!r} does not expose an exact_nash_conv evaluator"
            )

        def _build(env: EpisodeEnv, seat: SeatId) -> EpistemicParticipant:
            return self.build_agent(env, seat, genome, self.seed)

        def _fork(agent: EpistemicParticipant) -> EpistemicParticipant:
            if isinstance(agent, CounterArcAgent):
                return agent.fork()
            raise TypeError(f"cannot fork participant of type {type(agent).__name__}")

        result = self.package.exact_nash_conv(
            _build,
            participant_forker=_fork,
            small_blind=small_blind,
            big_blind=big_blind,
            raise_amount=raise_amount,
            allowed_raise_num=allowed_raise_num,
        )
        return dict(result)

    def run_ablation(
        self,
        champion: HarnessGenome,
        baseline: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        opponent_name: str | None = None,
    ) -> dict[str, Any]:
        def _score(genome: HarnessGenome) -> float:
            summary = self.run_crossplay(genome, presets, opponent_name=opponent_name)
            return float(summary.candidate.mean_normalized_utility)

        return self.ablation.run(
            champion,
            baseline,
            score_fn=_score,
            cache_hits_fn=lambda: self.cache_hits,
        )

    def _run_psro_summaries(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        record_in_league: bool = True,
        anchor_only: bool = False,
        export_world_snapshots: bool | None = None,
    ) -> tuple[tuple[DealSummary, ...], EvaluationSummary, dict[str, Any]]:
        def _eval_matchup(
            cand_genome: HarnessGenome,
            chunk: Sequence[Mapping[str, Any]],
            opp_name: str | None,
            opp_genome: HarnessGenome | None,
            cand_pid: str,
            opp_pid: str,
        ) -> tuple[tuple[DealSummary, ...], EvaluationSummary, dict[str, Any]]:
            return self.evaluate_deals(
                cand_genome,
                chunk,
                opponent_name=opp_name,
                opponent_genome=opp_genome,
                candidate_policy_id=cand_pid,
                opponent_policy_id=opp_pid,
                export_world_snapshots=export_world_snapshots,
            )

        summaries, combined, usage = self.psro.run_psro_deals(
            genome,
            presets,
            evaluate_matchup=_eval_matchup,
            record_in_league=record_in_league,
            anchor_only=anchor_only,
        )
        self.last_compute_usage = usage
        self.last_evaluation = combined
        return summaries, combined, usage

    def accept_into_league(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
    ) -> EvaluationSummary:
        return self.run_psro_step(genome, presets)

    def run_psro_step(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
    ) -> EvaluationSummary:
        _summaries, summary, _usage = self._run_psro_summaries(genome, presets)
        return summary

    def evaluate_batch(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        mode: str = "crossplay",
        opponent_name: str | None = None,
        opponent_genome: HarnessGenome | None = None,
        record_in_league: bool = True,
        run_tier_b: bool = False,
        anchor_only: bool = False,
    ) -> BatchEvalResult:
        export_snapshots = self.archive is not None or self.export_world_snapshots
        if str(mode) == "psro":
            deal_summaries, summary, compute_usage = self._run_psro_summaries(
                genome,
                presets,
                record_in_league=record_in_league,
                anchor_only=anchor_only,
                export_world_snapshots=export_snapshots,
            )
        else:
            deal_summaries, summary, compute_usage = self.evaluate_deals(
                genome,
                presets,
                opponent_name=opponent_name,
                opponent_genome=opponent_genome,
                export_world_snapshots=export_snapshots,
            )
        result = self.harvester.build_batch_eval_result(
            self.package,
            genome,
            deal_summaries,
            summary,
            compute_usage,
            archive=self.archive,
            cost_objective=self.cost_objective,
        )
        if run_tier_b and deal_summaries:
            deals = tuple(item.deal for item in deal_summaries)
            tier_b = self.run_anti_cipher_tier_b(deals, genome=genome)
            meta = dict(result.metadata)
            meta["anti_cipher_tier_b"] = tier_b
            meta["anti_cipher_tier_b_passed"] = bool(tier_b.get("passed", True))
            result = BatchEvalResult(
                genome_id=result.genome_id,
                scenarios=result.scenarios,
                aggregate_objectives=result.aggregate_objectives,
                primary_score=result.primary_score,
                metrics_by_faction=result.metrics_by_faction,
                worlds=result.worlds,
                metadata=meta,
                compute_usage=result.compute_usage,
            )
        return result

    def run_exploitability(
        self,
        target_genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        eval_presets: Sequence[Mapping[str, Any]] | None = None,
        steps: int = 4,
        proposer: Any | None = None,
        mutator: Any | None = None,
        rung0_validator: Rung0CheckFn | None = None,
    ) -> RegretReport:
        clean_presets = tuple(dict(preset) for preset in presets)
        clean_eval = (
            tuple(dict(preset) for preset in eval_presets) if eval_presets else None
        )
        target_slots = self.effective_target_slots(clean_presets, None)

        def evaluate_profile(genome: HarnessGenome) -> EvaluationSummary:
            return self.run_crossplay(
                genome, clean_presets, opponent_genome=target_genome
            )

        evaluate_heldout = None
        if clean_eval is not None:

            def _eval_ho(genome: HarnessGenome) -> EvaluationSummary:
                return self.run_crossplay(
                    genome, clean_eval, opponent_genome=target_genome
                )

            evaluate_heldout = _eval_ho

        effective_rung0 = rung0_validator
        if effective_rung0 is None:

            def _default_rung0(
                parent_genome: HarnessGenome, candidate_genome: HarnessGenome
            ) -> bool:
                payload_bank = (
                    self.archive.read_payload_bank()
                    if isinstance(self.archive, _ArchiveWithRootAndBank)
                    else None
                )
                gate = Rung0BehavioralGate(
                    schema=self.schema,
                    payload_bank=payload_bank,
                )
                return gate.check(parent_genome, candidate_genome).passed

            effective_rung0 = _default_rung0

        regret_eval = UnilateralRegretEvaluator(
            evaluate_profile,
            proposer=proposer,
            mutator=mutator,
            schema=self.schema,
            rung0_validator=effective_rung0,
            target_slots=target_slots,
            max_mutations=max(1, int(steps)),
            archive=self.archive,
        )
        return regret_eval.evaluate(
            target_genome,
            evaluate_heldout=evaluate_heldout,
        )


__all__ = [
    "DealCacheKey",
    "DealSummary",
    "MatchEvaluator",
    "ParallelBatchResult",
    "ParallelMatchExecutor",
    "merge_compute_usages",
    "sum_session_usage",
]
