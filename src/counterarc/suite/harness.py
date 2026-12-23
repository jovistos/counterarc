"""Unified benchmark, evaluation, PSRO, and exploitability harness."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.archive.rung0_gate import canonical_genome_hash
from counterarc.core.epistemic_ir import GroupSpaceMode, normalize_group_space_mode
from counterarc.core.genome_schema import (
    DEFAULT_COGNITIVE_SCHEMA,
    GEN0_GENOME,
    GenomeSchema,
    HarnessGenome,
    ReflectiveCase,
)
from counterarc.core.llm import LLMClient
from counterarc.core.ports import EpisodeEnv, EpistemicParticipant
from counterarc.core.topology import SeatId
from counterarc.critic.postmortem import EpistemicCritic
from counterarc.league.anti_cipher import FrozenListenerGate
from counterarc.league.metagame import MetaGameLeague
from counterarc.league.regret import RegretReport, UnilateralRegretEvaluator
from counterarc.league.runner import (
    DealEvaluationResult,
    DuplicateMatchRunner,
    EvaluationSummary,
)
from counterarc.league.stats import PairedComparisonReport, compare_deal_outcomes
from counterarc.optimizers.protocol import BatchEvalResult, ScenarioResult
from counterarc.runtime.agent import CounterArcAgent

from .executor import ParallelMatchExecutor
from .package import EnvironmentPackage, OpponentBuildContext


class BenchmarkSuite:
    """Single environment-agnostic facade for cross-play, PSRO, and evolution."""

    def __init__(
        self,
        package: EnvironmentPackage,
        *,
        client: LLMClient | None = None,
        embedder: Any | None = None,
        seed: int = 0,
        concurrency: int = 1,
        best_of_n: int = 1,
        group_space_mode: str | bool | None = None,
        use_llm_for_actions: bool = True,
        archive: Any | None = None,
        critic: EpistemicCritic | None = None,
        league: MetaGameLeague | None = None,
        schema: GenomeSchema = DEFAULT_COGNITIVE_SCHEMA,
        max_stages: int = 2_000,
    ) -> None:
        self.package = package
        self.client = client or LLMClient(provider="stub")
        self.embedder = embedder
        self.seed = int(seed)
        self.concurrency = max(1, int(concurrency))
        self.best_of_n = max(1, int(best_of_n))
        self.group_space_mode: GroupSpaceMode = normalize_group_space_mode(
            group_space_mode
            if group_space_mode is not None
            else package.default_group_space_mode
        )
        self.use_llm_for_actions = bool(use_llm_for_actions)
        self.archive = archive
        self.critic = critic or EpistemicCritic()
        self.league = league
        self.schema = schema
        self.max_stages = int(max_stages)
        self.anti_cipher_gate = FrozenListenerGate()
        self.last_compute_usage: dict[str, Any] = {}
        self.last_evaluation: EvaluationSummary | None = None
        self._league_genomes: dict[str, HarnessGenome] = {}
        self._league_loaded = False
        self._deal_cache: dict[tuple[str, str, str, int], DealEvaluationResult] = {}

    # -- Participant construction ---------------------------------------
    def _counterarc_agent(
        self,
        env: EpisodeEnv,
        seat: SeatId,
        genome: HarnessGenome,
        seed: int,
    ) -> CounterArcAgent:
        _ = seed
        epistemic_seed = env.epistemic_seed(seat)
        probe_client = None if self.client.is_stub else self.client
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
            use_llm_for_actions=self.use_llm_for_actions,
        )

    def _counterarc_from_context(
        self,
        env: EpisodeEnv,
        seat: SeatId,
        context: OpponentBuildContext,
    ) -> EpistemicParticipant:
        return self._counterarc_agent(
            env, seat, context.genome or GEN0_GENOME, context.seed
        )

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
            participant_factory=self._counterarc_from_context,
            metadata={"environment": self.package.name},
        )

    def _resolve_policy_genome(self, policy_id: str) -> HarnessGenome | None:
        if policy_id in self._league_genomes:
            return self._league_genomes[policy_id]
        if self.archive is None:
            return None
        try:
            for row in self.archive.ledger():
                if str(row.get("genome_id")) == str(policy_id):
                    candidate_id = str(row.get("candidate_id"))
                    genome = self.archive.load_genome(candidate_id)
                    self._league_genomes[policy_id] = genome
                    return genome
        except (FileNotFoundError, KeyError, ValueError):
            return None
        return None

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
        genome = self._resolve_policy_genome(policy_id)
        if genome is not None:
            return self._counterarc_agent(env, seat, genome, seed)
        raise KeyError(
            f"unknown opponent policy {policy_id!r} for environment {self.package.name!r}"
        )

    def _participant_builder(
        self,
        candidate_genome: HarnessGenome,
        *,
        opponent_genome: HarnessGenome | None = None,
    ):
        def build(env: EpisodeEnv, assignment: Any, seed: int) -> EpistemicParticipant:
            if assignment.owner == "candidate":
                return self._counterarc_agent(
                    env, assignment.seat_id, candidate_genome, seed
                )
            if opponent_genome is not None:
                return self._counterarc_agent(
                    env, assignment.seat_id, opponent_genome, seed
                )
            return self._build_opponent(env, assignment.seat_id, assignment.policy_id, seed)

        return build

    def _counter_provider(self, agent: EpistemicParticipant) -> Mapping[str, int]:
        if isinstance(agent, CounterArcAgent):
            return agent.counters
        return {}

    # -- Slot gating and preset helpers ---------------------------------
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

    # -- Cross-play -----------------------------------------------------
    def _evaluate_deals(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        opponent_name: str | None = None,
        opponent_genome: HarnessGenome | None = None,
        candidate_policy_id: str = "candidate",
        opponent_policy_id: str | None = None,
    ) -> tuple[tuple[DealEvaluationResult, ...], EvaluationSummary, dict[str, Any]]:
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
        builder = self._participant_builder(
            genome, opponent_genome=opponent_genome
        )
        def env_factory(preset: Mapping[str, Any], seed: int) -> EpisodeEnv:
            if self.group_space_mode != "off" and "group_space_mode" not in preset:
                return self.package.env_factory(
                    {**preset, "group_space_mode": self.group_space_mode}, seed
                )
            return self.package.env_factory(preset, seed)

        runner = DuplicateMatchRunner(
            env_factory=env_factory,
            participant_builder=builder,
            anti_cipher_gate=self.anti_cipher_gate,
            counter_provider=self._counter_provider,
            base_seed=self.seed,
            max_stages=self.max_stages,
        )
        executor = ParallelMatchExecutor(
            client=self.client,
            concurrency=self.concurrency,
            base_seed=self.seed,
        )

        genome_hash = canonical_genome_hash(genome)
        opp_cache_id = (
            f"genome:{canonical_genome_hash(opponent_genome)}"
            if opponent_genome is not None
            else str(opponent_policy_id)
        )

        def evaluate_deal(deal_index: int, preset: Mapping[str, Any]) -> DealEvaluationResult:
            preset_digest = hashlib.sha256(
                json.dumps(dict(preset), sort_keys=True, default=str).encode()
            ).hexdigest()[:16]
            cache_key = (
                genome_hash,
                opp_cache_id,
                preset_digest,
                int(runner.deal_seed(deal_index)),
            )
            cached = self._deal_cache.get(cache_key)
            if cached is not None:
                return cached
            result = runner.run_deal(
                preset,
                deal_id=f"deal_{deal_index:04d}",
                deal_index=deal_index,
                candidate_policy_id=candidate_policy_id,
                opponent_policy_id=opponent_policy_id,
            )
            self._deal_cache[cache_key] = result
            return result

        batch = executor.run(tuple(enumerate(clean_presets)), evaluate_deal)
        deals = tuple(batch.results)
        self.last_compute_usage = batch.compute_usage
        summary = EvaluationSummary.from_deals(deals)
        self.last_evaluation = summary
        return deals, summary, batch.compute_usage

    def run_crossplay(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        opponent_name: str | None = None,
        opponent_genome: HarnessGenome | None = None,
    ) -> EvaluationSummary:
        _deals, summary, _usage = self._evaluate_deals(
            genome,
            presets,
            opponent_name=opponent_name,
            opponent_genome=opponent_genome,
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
        """Paired duplicate-deal comparison of ``genome_a`` vs ``genome_b``."""
        deals_a, _sum_a, _u_a = self._evaluate_deals(
            genome_a,
            presets,
            opponent_name=opponent_name,
            opponent_genome=opponent_genome,
        )
        deals_b, _sum_b, _u_b = self._evaluate_deals(
            genome_b,
            presets,
            opponent_name=opponent_name,
            opponent_genome=opponent_genome,
        )
        utils_a = [float(d.candidate.mean_normalized_utility) for d in deals_a]
        utils_b = [float(d.candidate.mean_normalized_utility) for d in deals_b]
        wins_a = [float(d.candidate.win_rate) for d in deals_a]
        wins_b = [float(d.candidate.win_rate) for d in deals_b]
        return compare_deal_outcomes(
            utils_a, utils_b, wins_a, wins_b, seed=self.seed
        )

    # -- Critique and batch evaluation ----------------------------------
    def _critique_deal(
        self, deal: DealEvaluationResult
    ) -> tuple[tuple[ReflectiveCase, ...], dict[str, Any]]:
        cases: list[ReflectiveCase] = []
        worlds: dict[str, Any] = {}
        first = True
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
                    diagnostic_rules=rules,
                    diagnostic_context=deal,
                )
                first = False
                cases.extend(report.cases)
                opponent_id = str(deal.opponent_policy_id or "opponent")
                worlds[
                    f"{opponent_id}_{deal.deal_id}_rot{rotation.rotation_index}_{seat}"
                ] = (world, "main")
        return tuple(cases), worlds

    def _merge_compute_usage(
        self, usages: Sequence[Mapping[str, Any]]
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
            "concurrency": self.concurrency,
            "sessions": sessions,
        }

    def _batch_from_deals(
        self,
        genome: HarnessGenome,
        deals: Sequence[DealEvaluationResult],
        summary: EvaluationSummary,
        compute_usage: Mapping[str, Any],
    ) -> BatchEvalResult:
        scenarios: list[ScenarioResult] = []
        worlds: dict[str, Any] = {}
        grouped: dict[int, list[DealEvaluationResult]] = {}
        for deal in deals:
            grouped.setdefault(int(deal.preset_index), []).append(deal)
        for preset_index in sorted(grouped):
            group = grouped[preset_index]
            scores: list[float] = []
            objective_values: dict[str, list[float]] = {}
            cases: list[ReflectiveCase] = []
            deal_ids: list[str] = []
            opponent_ids: list[str] = []
            for deal in group:
                score, objectives = self.package.extract_objectives(deal)
                deal_cases, deal_worlds = self._critique_deal(deal)
                worlds.update(deal_worlds)
                scores.append(float(score))
                deal_ids.append(deal.deal_id)
                opponent_ids.append(str(deal.opponent_policy_id or "opponent"))
                cases.extend(deal_cases)
                for key, value in objectives.items():
                    objective_values.setdefault(str(key), []).append(float(value))
            mean_objectives = {
                key: sum(values) / len(values)
                for key, values in objective_values.items()
            }
            scenarios.append(
                ScenarioResult(
                    scenario_id=f"deal_{preset_index:04d}",
                    score=sum(scores) / len(scores),
                    objectives=mean_objectives,
                    reflective_cases=tuple(cases),
                    metadata={
                        "deal_id": deal_ids[0] if len(deal_ids) == 1 else None,
                        "preset_index": int(preset_index),
                        "deal_ids": deal_ids,
                        "opponent_policy_ids": opponent_ids,
                    },
                )
            )
        metrics_by_faction = {
            str(faction): aggregate.as_dict()
            for faction, aggregate in summary.candidate_by_faction.items()
        }
        anti_cipher_passed = all(
            bool(rot.anti_cipher.passed)
            for deal in deals
            for rot in deal.rotations
        ) if deals else True
        anti_cipher_violations = sorted(
            {
                str(violation)
                for deal in deals
                for rot in deal.rotations
                for violation in rot.anti_cipher.violations
            }
        )
        return BatchEvalResult.from_scenarios(
            genome.genome_id,
            scenarios,
            metrics_by_faction=metrics_by_faction,
            worlds=worlds,
            metadata={
                "environment": self.package.name,
                "deals": len(deals),
                "topology": deals[0].topology.model_dump() if deals else {},
                "anti_cipher_passed": anti_cipher_passed,
                "anti_cipher_violations": anti_cipher_violations,
            },
            compute_usage=dict(compute_usage),
        )

    def evaluate_batch(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        mode: str = "crossplay",
        opponent_name: str | None = None,
        opponent_genome: HarnessGenome | None = None,
        record_in_league: bool = True,
    ) -> BatchEvalResult:
        if str(mode) == "psro":
            deals, summary, compute_usage = self._run_psro_deals(
                genome, presets, record_in_league=record_in_league
            )
        else:
            deals, summary, compute_usage = self._evaluate_deals(
                genome,
                presets,
                opponent_name=opponent_name,
                opponent_genome=opponent_genome,
            )
        return self._batch_from_deals(genome, deals, summary, compute_usage)

    # -- PSRO -----------------------------------------------------------
    def _topology_for_presets(self, presets: Sequence[Mapping[str, Any]]) -> Any:
        if not presets:
            raise ValueError("presets must be non-empty")
        return self.package.env_factory(presets[0], self.seed).topology()

    def _ensure_league(self, presets: Sequence[Mapping[str, Any]]) -> MetaGameLeague:
        if self.league is None:
            league: MetaGameLeague | None = None
            if self.archive is not None and not self._league_loaded:
                state = self.archive.read_metagame_state()
                if state:
                    try:
                        league = MetaGameLeague.from_dict(state)
                    except (KeyError, TypeError, ValueError):
                        league = None
            if league is None:
                topology = self._topology_for_presets(presets)
                league = MetaGameLeague(
                    payoff_kind=topology.payoff_kind,
                    baseline_utility=topology.baseline_utility,
                    anchor_policy_ids=self.package.psro_anchor_opponents,
                    seed=self.seed,
                )
            self.league = league
        self._league_loaded = True
        for name in self.package.psro_anchor_opponents:
            if name not in self.league.policy_ids:
                self.league.add_policy(name)
        return self.league

    def _run_psro_deals(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        record_in_league: bool = True,
    ) -> tuple[tuple[DealEvaluationResult, ...], EvaluationSummary, dict[str, Any]]:
        clean_presets = tuple(dict(preset) for preset in presets)
        if not clean_presets:
            raise ValueError("presets must be non-empty")
        league = self._ensure_league(clean_presets)
        candidate_policy_id = genome.genome_id
        # Select matchup opponents *before* inserting candidate_policy_id so an
        # unplayed 0.5-padded row does not distort the equilibrium mixture.
        selected = league.select_matchup_opponents(
            exclude=(candidate_policy_id,), max_support=3
        )
        if record_in_league and candidate_policy_id not in league.policy_ids:
            league.add_policy(candidate_policy_id)
        self._league_genomes[candidate_policy_id] = genome
        if not selected:
            selected = tuple(
                name
                for name in self.package.psro_anchor_opponents
                if name != candidate_policy_id
            )[:1] or (self.package.default_opponent,)
        all_deals: list[DealEvaluationResult] = []
        usages: list[Mapping[str, Any]] = []
        for opponent_policy_id in selected:
            opponent_genome = self._resolve_policy_genome(opponent_policy_id)
            if opponent_policy_id not in self.package.opponents and opponent_genome is None:
                continue
            deals, summary, usage = self._evaluate_deals(
                genome,
                clean_presets,
                opponent_name=(
                    opponent_policy_id if opponent_genome is None else None
                ),
                opponent_genome=opponent_genome,
                candidate_policy_id=candidate_policy_id,
                opponent_policy_id=opponent_policy_id,
            )
            usages.append(usage)
            if record_in_league:
                league.record_evaluation(
                    focal_policy_id=candidate_policy_id,
                    opponent_policy_id=opponent_policy_id,
                    candidate_by_faction=summary.candidate_by_faction,
                    opponent_mean_normalized_utility=summary.opponent.mean_normalized_utility,
                    opponent_by_faction=summary.opponent_by_faction,
                )
            all_deals.extend(deals)
        if record_in_league and self.archive is not None:
            self.archive.write_metagame_state(league)
        compute_usage = self._merge_compute_usage(usages)
        self.last_compute_usage = compute_usage
        if not all_deals:
            combined = EvaluationSummary.from_deals(())
            return (), combined, compute_usage
        combined = EvaluationSummary.from_deals(all_deals)
        self.last_evaluation = combined
        return tuple(all_deals), combined, compute_usage

    def run_psro_step(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
    ) -> EvaluationSummary:
        _deals, summary, _usage = self._run_psro_deals(genome, presets)
        return summary

    # -- Exploitability -------------------------------------------------
    def run_exploitability(
        self,
        target_genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
        *,
        steps: int = 4,
        proposer: Any | None = None,
        mutator: Any | None = None,
    ) -> RegretReport:
        clean_presets = tuple(dict(preset) for preset in presets)
        target_slots = self.effective_target_slots(clean_presets, None)

        def evaluate_profile(genome: HarnessGenome) -> EvaluationSummary:
            return self.run_crossplay(
                genome,
                clean_presets,
                opponent_genome=target_genome,
            )

        evaluator = UnilateralRegretEvaluator(
            evaluate_profile,
            proposer=proposer,
            mutator=mutator,
            target_slots=target_slots,
            max_mutations=max(1, int(steps)),
        )
        return evaluator.evaluate(target_genome)


__all__ = ["BenchmarkSuite"]
