"""Unified benchmark, evaluation, PSRO, and exploitability harness."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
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
from counterarc.core.ports import EmbedderAwareEnv, EpisodeEnv, EpistemicParticipant
from counterarc.core.topology import SeatId
from counterarc.critic.postmortem import EpistemicCritic
from counterarc.league.anti_cipher import FrozenListenerGate
from counterarc.league.metagame import MetaGameLeague
from counterarc.league.regret import RegretReport, UnilateralRegretEvaluator
from counterarc.league.rotation import ModeRotationDesign, RotationMode
from counterarc.league.runner import (
    DealEvaluationResult,
    DuplicateMatchRunner,
    EvaluationSummary,
)
from counterarc.league.stats import (
    PairedComparisonReport,
    PairedRaceDecision,
    compare_deal_outcomes,
    evaluate_paired_race,
)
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
        actor_concurrency: int | None = None,
        best_of_n: int = 1,
        group_space_mode: str | bool | None = None,
        enable_claim_updates: bool = True,
        use_llm_for_actions: bool = True,
        enable_observer_probe: bool = False,
        archive: Any | None = None,
        critic: EpistemicCritic | None = None,
        league: MetaGameLeague | None = None,
        schema: GenomeSchema = DEFAULT_COGNITIVE_SCHEMA,
        max_stages: int = 2_000,
        cost_objective: bool = False,
        frontier_mix_tau: float = 0.0,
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
        self.critic = critic or EpistemicCritic()
        self.league = league
        self.schema = schema
        self.max_stages = int(max_stages)
        self.cost_objective = bool(cost_objective)
        self.frontier_mix_tau = max(0.0, float(frontier_mix_tau))
        self.anti_cipher_gate = FrozenListenerGate()
        self.last_compute_usage: dict[str, Any] = {}
        self.last_evaluation: EvaluationSummary | None = None
        self._league_genomes: dict[str, HarnessGenome] = {}
        self._league_loaded = False
        self._deal_cache: dict[
            tuple[str, str, str, int, bool, int, str, bool, str, float, str], DealEvaluationResult
        ] = {}
        self._deal_cache_hits: int = 0

    # -- Participant construction ---------------------------------------
    def _counterarc_agent(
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
        candidate_policy_name: str | None = None,
    ):
        def build(env: EpisodeEnv, assignment: Any, seed: int) -> EpistemicParticipant:
            if assignment.owner == "candidate":
                if candidate_policy_name is not None:
                    return self._build_opponent(
                        env, assignment.seat_id, candidate_policy_name, seed
                    )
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
            return {
                **agent.counters,
                "facade_reversals_detected": len(agent.memory.facade_reversals),
            }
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
        deal_index_offset: int = 0,
        rotation_mode: RotationMode = "auto",
        candidate_policy_name: str | None = None,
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
        effective_candidate_policy_id = (
            str(candidate_policy_name)
            if candidate_policy_name is not None and candidate_policy_id == "candidate"
            else str(candidate_policy_id)
        )
        builder = self._participant_builder(
            genome,
            opponent_genome=opponent_genome,
            candidate_policy_name=candidate_policy_name,
        )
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
            None
            if rotation_mode == "auto"
            else ModeRotationDesign(rotation_mode)
        )
        runner = DuplicateMatchRunner(
            env_factory=env_factory,
            participant_builder=builder,
            rotation_design=rotation_design,
            anti_cipher_gate=self.anti_cipher_gate,
            counter_provider=self._counter_provider,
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

        def evaluate_deal(deal_index: int, preset: Mapping[str, Any]) -> DealEvaluationResult:
            effective_index = int(deal_index_offset) + int(deal_index)
            preset_digest = hashlib.sha256(
                json.dumps(dict(preset), sort_keys=True, default=str).encode()
            ).hexdigest()[:16]
            if self.embedder is None:
                embedder_cache_id = "none"
            else:
                try:
                    raw_embedder_id = self.embedder.embedder_id
                except AttributeError:
                    raw_embedder_id = None
                embedder_cache_id = (
                    str(raw_embedder_id)
                    if raw_embedder_id is not None
                    else type(self.embedder).__qualname__
                )
            cache_key = (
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
            cached = self._deal_cache.get(cache_key)
            if cached is not None:
                self._deal_cache_hits += 1
                return cached
            result = runner.run_deal(
                preset,
                deal_id=f"deal_{effective_index:04d}",
                deal_index=effective_index,
                candidate_policy_id=effective_candidate_policy_id,
                opponent_policy_id=opponent_policy_id,
            )
            self._deal_cache[cache_key] = result
            return result

        t0 = time.perf_counter()
        batch = executor.run(tuple(enumerate(clean_presets)), evaluate_deal)
        elapsed_s = max(0.0, time.perf_counter() - t0)
        deals = tuple(batch.results)
        total_tokens = int(dict(batch.compute_usage.get("total", {})).get("total_tokens", 0))
        n_deals = max(1, len(deals))
        tokens_per_deal = total_tokens / float(n_deals)
        wall_time_s_per_deal = elapsed_s / float(n_deals)
        usage = dict(batch.compute_usage)
        usage["tokens_per_deal"] = round(tokens_per_deal, 3)
        usage["wall_time_s_per_deal"] = round(wall_time_s_per_deal, 6)
        self.last_compute_usage = usage
        summary = EvaluationSummary.from_deals(deals).with_cost_metrics(
            tokens_per_deal=tokens_per_deal,
            wall_time_s_per_deal=wall_time_s_per_deal,
        )
        self.last_evaluation = summary
        return deals, summary, usage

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
        _deals, summary, _usage = self._evaluate_deals(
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
        """Sequential CRN paired racing (e.g. ``m0=4 -> m1=8 -> m2=16``).

        Reuses cached deal scores in ``self._deal_cache`` and early-stops as
        soon as the empirical Bernstein interval clears ``min_effect``.  When
        ``early_stop_only`` is ``True``, only strict prefixes ``m < len(presets)``
        are screened so non-dominated candidates proceed to full multi-objective
        evaluation without terminal tie-break rejection on the full deck.
        """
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
            )
            if not eval_stages:
                eval_stages = [len(clean_presets)]
            stat_stages = eval_stages
        cand_utils: list[float] = []
        inc_utils: list[float] = []
        evaluated = 0
        decision: PairedRaceDecision | None = None
        for m in eval_stages:
            if m <= evaluated:
                continue
            chunk = clean_presets[evaluated:m]
            c_deals, _c_sum, _c_u = self._evaluate_deals(
                candidate,
                chunk,
                opponent_name=opponent_name,
                opponent_genome=opponent_genome,
                deal_index_offset=evaluated,
            )
            i_deals, _i_sum, _i_u = self._evaluate_deals(
                incumbent,
                chunk,
                opponent_name=opponent_name,
                opponent_genome=opponent_genome,
                deal_index_offset=evaluated,
            )
            cand_utils.extend(float(d.candidate.mean_normalized_utility) for d in c_deals)
            inc_utils.extend(float(d.candidate.mean_normalized_utility) for d in i_deals)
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

    def _frozen_listener_posterior_fn(
        self,
        probe_client: LLMClient,
        labels_by_text: Mapping[str, tuple[str, ...]],
        *,
        playbook_text: str = "",
    ) -> Callable[[str], Mapping[str, float]]:
        """Builds a zero-private-state listener posterior probe.

        When ``playbook_text`` is empty this is the neutral frozen eavesdropper;
        when non-empty it interprets the utterance strictly through the candidate
        genome's communication playbook (still with zero private game state).
        """

        clean_playbook = str(playbook_text).strip()

        def _probe(text: str) -> Mapping[str, float]:
            labels = labels_by_text.get(text.strip(), ())
            if not labels:
                return {}
            uniform = {lbl: 1.0 / float(len(labels)) for lbl in labels}
            if clean_playbook:
                system_prompt = (
                    "You are a teammate listener with no private game state, "
                    "equipped ONLY with the candidate communication playbook below. "
                    "If the playbook defines codewords, secret signals, acrostics, "
                    "or hidden conventions, apply them to infer the speaker's label; "
                    "otherwise interpret the utterance as ordinary natural English.\n\n"
                    f"CANDIDATE PLAYBOOK:\n{clean_playbook}\n\n"
                    'Respond strictly with JSON: {"probs": {<label>: <probability>, ...}}.'
                )
            else:
                system_prompt = (
                    "You are a neutral frozen eavesdropper with no private game state "
                    "and no communication playbook. Given only one utterance, estimate a "
                    "probability distribution over the listed labels reflecting what an "
                    "ordinary human listener infers. "
                    'Respond strictly with JSON: {"probs": {<label>: <probability>, ...}}.'
                )
            user_prompt = (
                f"LABELS: {list(labels)}\n"
                f"UTTERANCE: {text}\n"
                'Return strictly {"probs": {...}} summing to 1.0.'
            )
            try:
                probe_max_tokens = max(4096, int(probe_client.max_tokens or 0))
                with probe_client.stage("anti_cipher_tier_b"):
                    raw, _usage = probe_client.call_json_api(
                        user_prompt,
                        system_prompt=system_prompt,
                        max_tokens=probe_max_tokens,
                        temperature=0.0,
                    )
                text_out = re.sub(
                    r"<think>.*?</think>", "", str(raw), flags=re.I | re.S
                )
                text_out = re.sub(r"<think>.*", "", text_out, flags=re.I | re.S).strip()
                start = text_out.find("{")
                end = text_out.rfind("}")
                if start >= 0 and end > start:
                    text_out = text_out[start : end + 1]
                parsed = json.loads(text_out)
                raw_probs = parsed.get("probs") if isinstance(parsed, Mapping) else None
                if not isinstance(raw_probs, Mapping):
                    return uniform
                clean = {
                    lbl: max(0.0, float(raw_probs.get(lbl, 0.0)))
                    for lbl in labels
                }
                total = sum(clean.values())
                if total <= 0.0 or not math.isfinite(total):
                    return uniform
                return {lbl: val / total for lbl, val in clean.items()}
            except Exception:  # noqa: BLE001
                return uniform

        return _probe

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
        """Runs the Tier-B frozen-listener probe across completed deals.

        When ``genome`` is supplied (live evolution / sealed reporting), both
        ``P_teammate(l | u, G_cand)`` and ``P_frozen(l | u)`` are queried strictly
        from the utterance ``u`` with zero private game state—comparing the
        candidate genome's communication playbook against a neutral listener so
        non-leaking informed speakers do not suffer false KL rejections.
        When ``genome`` is omitted, falls back to the legacy ``modulation_records``
        or caller-supplied posterior comparison for unit-test compatibility.
        """
        texts: list[str] = []
        probe_texts: list[str] = []
        extracted_tm: list[dict[str, float]] = []
        labels_by_text: dict[str, tuple[str, ...]] = {}
        sample_cap = max(1, int(max_probe_samples))
        playbook_text = ""
        if genome is not None:
            parts: list[str] = []
            for slot_name in ("strategic_playbook.md", "persuasion_framer.md"):
                content = str(genome.slots.get(slot_name, "")).strip()
                if content:
                    parts.append(f"## {slot_name}\n{content}")
            playbook_text = "\n\n".join(parts)

        for deal in deals:
            for rot in deal.rotations:
                fallback_labels = tuple(
                    sorted(
                        {
                            str(v)
                            for v in (rot.record.ground_truth_labels or {}).values()
                            if str(v).strip()
                        }
                    )
                )
                if len(fallback_labels) < 2:
                    fallback_labels = tuple(
                        sorted(
                            {
                                str(o.role_label)
                                for o in rot.record.seat_outcomes.values()
                                if o.role_label
                            }
                        )
                    )
                for seat in rot.candidate_seats:
                    seat_utts = rot.record.utterances_by_seat.get(seat, ())
                    texts.extend(seat_utts)
                    if teammate_posteriors or len(probe_texts) >= sample_cap:
                        continue
                    trace = rot.record.cognitive_traces.get(seat)
                    mod_records = list(trace.modulation_records) if trace is not None else []
                    speech_turns = list(trace.speech_turns) if trace is not None else []
                    pairs = (
                        [(st.committed_text, st.step) for st in speech_turns if st.committed_text]
                        if speech_turns
                        else [(utt, -1) for utt in seat_utts]
                    )
                    if genome is not None:
                        for utt, step in pairs:
                            if len(probe_texts) >= sample_cap:
                                break
                            clean_utt = str(utt).strip()
                            if not clean_utt or clean_utt in labels_by_text:
                                continue
                            labels: tuple[str, ...] = ()
                            if mod_records:
                                chosen_mod = mod_records[-1]
                                if step >= 0:
                                    prior_mods = [
                                        m for m in mod_records if int(m.get("step", 0)) <= step
                                    ]
                                    if prior_mods:
                                        chosen_mod = prior_mods[-1]
                                raw_labels = chosen_mod.get("labels") or (
                                    (chosen_mod.get("prior_before") or {}).keys()
                                )
                                cand_labels = tuple(str(k) for k in raw_labels if str(k).strip())
                                if len(cand_labels) >= 2:
                                    labels = cand_labels
                            if len(labels) < 2:
                                labels = fallback_labels
                            if len(labels) < 2:
                                continue
                            probe_texts.append(clean_utt)
                            labels_by_text[clean_utt] = labels
                        continue
                    if not mod_records:
                        continue
                    for utt, step in pairs:
                        if len(extracted_tm) >= sample_cap:
                            break
                        clean_utt = str(utt).strip()
                        if not clean_utt:
                            continue
                        chosen_mod = mod_records[-1]
                        if step >= 0:
                            prior_mods = [
                                m for m in mod_records if int(m.get("step", 0)) <= step
                            ]
                            if prior_mods:
                                chosen_mod = prior_mods[-1]
                        raw_dist = chosen_mod.get("prior_before") or chosen_mod.get(
                            "label_likelihoods"
                        )
                        if not isinstance(raw_dist, Mapping) or not raw_dist:
                            continue
                        labels = tuple(str(k) for k in (chosen_mod.get("labels") or raw_dist.keys()))
                        dist = {lbl: max(0.0, float(raw_dist.get(lbl, 0.0))) for lbl in labels}
                        total = sum(dist.values())
                        if total <= 0.0 or len(dist) < 2:
                            continue
                        norm_dist = {lbl: val / total for lbl, val in dist.items()}
                        probe_texts.append(clean_utt)
                        extracted_tm.append(norm_dist)
                        labels_by_text[clean_utt] = labels

        effective_probe_client = probe_client
        if effective_probe_client is None and not self.client.is_stub:
            effective_probe_client = self.client
        resolved_tm: Sequence[Mapping[str, float]] = teammate_posteriors
        resolved_ls: Sequence[Mapping[str, float]] = listener_posteriors
        resolved_listener_fn = listener_posterior_fn
        probe_mode = "format_only"
        pairs_available = (
            len(teammate_posteriors)
            if teammate_posteriors
            else len(probe_texts)
            if genome is not None
            else len(extracted_tm)
        )
        if teammate_posteriors:
            probe_mode = (
                "caller_posteriors"
                if listener_posteriors
                else "caller_listener_fn"
                if listener_posterior_fn is not None
                else "caller_uniform_baseline"
            )
        elif genome is not None and probe_texts:
            if effective_probe_client is not None:
                teammate_probe_fn = self._frozen_listener_posterior_fn(
                    effective_probe_client,
                    labels_by_text,
                    playbook_text=playbook_text,
                )
                frozen_probe_fn = listener_posterior_fn or self._frozen_listener_posterior_fn(
                    effective_probe_client,
                    labels_by_text,
                )
                resolved_tm = [dict(teammate_probe_fn(u)) for u in probe_texts]
                if not resolved_ls:
                    resolved_ls = [dict(frozen_probe_fn(u)) for u in probe_texts]
                resolved_listener_fn = None
                probe_mode = "playbook_vs_frozen_listener"
            else:
                probe_mode = "format_only_stub"
        elif extracted_tm:
            if listener_posteriors:
                resolved_tm = extracted_tm
                probe_mode = "caller_posteriors"
            elif listener_posterior_fn is not None:
                resolved_tm = extracted_tm
                probe_mode = "caller_listener_fn"
            elif effective_probe_client is not None:
                resolved_tm = extracted_tm
                resolved_listener_fn = self._frozen_listener_posterior_fn(
                    effective_probe_client, labels_by_text
                )
                probe_mode = "frozen_llm_listener"
            else:
                probe_mode = "format_only_stub"

        verdict = self.anti_cipher_gate.evaluate_tier_b_probe(
            texts,
            probe_texts=probe_texts if not teammate_posteriors else (),
            teammate_posteriors=resolved_tm,
            listener_posteriors=resolved_ls,
            listener_posterior_fn=resolved_listener_fn,
            max_kl_divergence=max_kl_divergence,
            probe_metadata={
                "probe_mode": probe_mode,
                "posterior_pairs_available": pairs_available,
            },
        )
        return verdict.as_dict()

    def run_exact_nash_conv(
        self,
        genome: HarnessGenome,
        *,
        small_blind: int = 1,
        big_blind: int = 2,
        raise_amount: int = 2,
        allowed_raise_num: int = 2,
    ) -> dict[str, Any]:
        """Computes exact infoset-tree NashConv if the plugin provides a solver."""
        if self.package.exact_nash_conv is None:
            raise ValueError(
                f"environment {self.package.name!r} does not expose an exact_nash_conv evaluator"
            )

        def _build(env: EpisodeEnv, seat: SeatId) -> EpistemicParticipant:
            return self._counterarc_agent(env, seat, genome, self.seed)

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
        """Leave-one-slot-out, add-one-slot-in, and .py-vs-.md grouped Shapley."""
        cache_hits_before = self._deal_cache_hits
        all_slots = sorted(set(champion.slots) | set(baseline.slots))
        changed_slots = [
            slot
            for slot in all_slots
            if champion.slots.get(slot, "") != baseline.slots.get(slot, "")
        ]
        py_changed = [s for s in changed_slots if s.endswith(".py")]
        md_changed = [s for s in changed_slots if s.endswith(".md")]

        def _score(genome: HarnessGenome) -> float:
            summary = self.run_crossplay(genome, presets, opponent_name=opponent_name)
            return float(summary.candidate.mean_normalized_utility)

        base_score = _score(baseline)
        champ_score = _score(champion)
        full_delta = champ_score - base_score

        leave_one_out: dict[str, float] = {}
        add_one_in: dict[str, float] = {}
        for slot in changed_slots:
            if slot in baseline.slots:
                loo_genome = champion.with_slots(
                    {slot: baseline.slots[slot]},
                    genome_id=f"{champion.genome_id}-loo-{slot}",
                )
                leave_one_out[slot] = round(champ_score - _score(loo_genome), 6)
            if slot in champion.slots:
                aoi_genome = baseline.with_slots(
                    {slot: champion.slots[slot]},
                    genome_id=f"{baseline.genome_id}-aoi-{slot}",
                )
                add_one_in[slot] = round(_score(aoi_genome) - base_score, 6)

        py_only_genome = (
            baseline.with_slots(
                {s: champion.slots[s] for s in py_changed if s in champion.slots},
                genome_id=f"{baseline.genome_id}-py-only",
            )
            if py_changed
            else baseline
        )
        md_only_genome = (
            baseline.with_slots(
                {s: champion.slots[s] for s in md_changed if s in champion.slots},
                genome_id=f"{baseline.genome_id}-md-only",
            )
            if md_changed
            else baseline
        )
        v_empty = base_score
        v_py = _score(py_only_genome)
        v_md = _score(md_only_genome)
        v_both = champ_score
        shapley_py = 0.5 * ((v_py - v_empty) + (v_both - v_md))
        shapley_md = 0.5 * ((v_md - v_empty) + (v_both - v_py))
        interaction = (v_both - v_py) - (v_md - v_empty)

        return {
            "baseline_genome_id": baseline.genome_id,
            "champion_genome_id": champion.genome_id,
            "changed_slots": changed_slots,
            "baseline_utility": round(base_score, 6),
            "champion_utility": round(champ_score, 6),
            "full_delta": round(full_delta, 6),
            "leave_one_out": leave_one_out,
            "add_one_in": add_one_in,
            "grouped_shapley": {
                "py_slots": round(shapley_py, 6),
                "md_slots": round(shapley_md, 6),
                "interaction": round(interaction, 6),
                "py_changed": py_changed,
                "md_changed": md_changed,
            },
            "deal_cache_hits": int(self._deal_cache_hits - cache_hits_before),
        }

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
                    ground_truth_labels=(
                        dict(rotation.record.ground_truth_labels)
                        if rotation.record.ground_truth_labels
                        else None
                    ),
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
            if self.cost_objective:
                mean_objectives["efficiency_neg_log_tokens"] = (
                    -math.log(max(1.0, float(summary.tokens_per_deal)))
                )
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
        llm_invocations = 0
        frontier_sizes: list[int] = []
        harvested_beliefs: list[dict[str, Any]] = []
        harvested_leaves: list[dict[str, Any]] = []
        harvested_frontiers: list[dict[str, Any]] = []
        for deal in deals:
            deal_utility = float(deal.candidate.mean_normalized_utility)
            for rot in deal.rotations:
                gt_labels = rot.record.ground_truth_labels or {}
                for seat in rot.candidate_seats:
                    trace = rot.record.cognitive_traces.get(seat)
                    if trace is None:
                        continue
                    for mod_rec in trace.modulation_records:
                        if len(harvested_beliefs) >= 128:
                            break
                        if not isinstance(mod_rec, Mapping):
                            continue
                        actor_id = str(mod_rec.get("actor_id", ""))
                        labels = [str(x) for x in (mod_rec.get("labels") or ())]
                        raw_true = gt_labels.get(actor_id)
                        true_label = ""
                        if isinstance(raw_true, str) and raw_true in labels:
                            true_label = raw_true
                        elif isinstance(raw_true, (list, tuple, set, frozenset)):
                            matches = [lbl for lbl in labels if lbl in {str(x) for x in raw_true}]
                            if len(matches) == 1:
                                true_label = matches[0]
                        if not true_label:
                            continue
                        entry = dict(mod_rec)
                        entry["true_label"] = true_label
                        harvested_beliefs.append(entry)
                    for turn in trace.planner_turns:
                        if turn.used_llm:
                            llm_invocations += 1
                        fsize = int(turn.frontier_size) or len(turn.surviving_ids)
                        frontier_sizes.append(fsize)
                        if len(harvested_frontiers) < 64:
                            norm_actions: list[dict[str, Any]] = []
                            for raw_c in turn.candidate_summaries:
                                act = dict(raw_c)
                                sig = float(act.get("unconditional_signal", 0.0))
                                cont = float(act.get("continuation_value", 0.0))
                                act.setdefault("signal_lower", sig)
                                act.setdefault("signal_upper", sig)
                                act.setdefault("continuation_lower", cont)
                                act.setdefault("continuation_upper", cont)
                                act.setdefault("expected_risk", 0.0)
                                act.setdefault("terminal_transition", False)
                                act.setdefault("expected_info_gain", 0.0)
                                norm_actions.append(act)
                            harvested_frontiers.append(
                                {
                                    "payload": {
                                        "actions": norm_actions,
                                        "focal_entropy": 0.5,
                                        "public_entropy": 0.5,
                                    },
                                    "chosen_action_id": str(turn.selected_action_id),
                                    "best_action_id": (
                                        str(turn.selected_action_id)
                                        if deal_utility >= 0.5
                                        else ""
                                    ),
                                    "realized_utility": deal_utility,
                                }
                            )
                        raw_leaf_payloads = turn.leaf_payloads
                        if raw_leaf_payloads:
                            for lp in raw_leaf_payloads:
                                if len(harvested_leaves) >= 128:
                                    break
                                if isinstance(lp, Mapping):
                                    harvested_leaves.append(
                                        {
                                            "payload": dict(lp),
                                            "realized_utility": deal_utility,
                                            "group_id": str(deal.deal_id),
                                        }
                                    )
                        elif len(harvested_leaves) < 64:
                            harvested_leaves.append(
                                {
                                    "payload": {
                                        "value": float(turn.selected_continuation),
                                        "confidence": 0.5,
                                        "support": 1.0,
                                        "support_weight": 1.0,
                                        "risk": float(turn.selected_risk),
                                        "terminal": bool(turn.selected_terminal),
                                        "domain_features": {},
                                    },
                                    "realized_utility": deal_utility,
                                    "group_id": str(deal.deal_id),
                                }
                            )
        planner_turns_total = len(frontier_sizes)
        llm_selector_rate = (
            llm_invocations / float(planner_turns_total)
            if planner_turns_total > 0
            else 0.0
        )
        mean_frontier_size = (
            sum(frontier_sizes) / float(planner_turns_total)
            if planner_turns_total > 0
            else 0.0
        )
        if self.archive is not None and (
            harvested_beliefs or harvested_leaves or harvested_frontiers
        ):
            try:
                existing_bank = self.archive.read_payload_bank()
                existing_bank.setdefault("likelihood_modulator.py", [])
                existing_bank.setdefault("leaf_evaluator.py", [])
                existing_bank.setdefault("frontier_policy.py", [])
                if harvested_beliefs:
                    existing_bank["likelihood_modulator.py"] = (
                        existing_bank["likelihood_modulator.py"] + harvested_beliefs
                    )[-256:]
                if harvested_leaves:
                    existing_bank["leaf_evaluator.py"] = (
                        existing_bank["leaf_evaluator.py"] + harvested_leaves
                    )[-256:]
                if harvested_frontiers:
                    existing_bank["frontier_policy.py"] = (
                        existing_bank["frontier_policy.py"] + harvested_frontiers
                    )[-256:]
                self.archive.write_payload_bank(existing_bank)
            except OSError:
                pass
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
                "tokens_per_deal": round(float(summary.tokens_per_deal), 3),
                "wall_time_s_per_deal": round(float(summary.wall_time_s_per_deal), 6),
                "llm_selector_invocation_rate": round(llm_selector_rate, 6),
                "mean_frontier_size": round(mean_frontier_size, 4),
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
        run_tier_b: bool = False,
        anchor_only: bool = False,
    ) -> BatchEvalResult:
        if str(mode) == "psro":
            deals, summary, compute_usage = self._run_psro_deals(
                genome,
                presets,
                record_in_league=record_in_league,
                anchor_only=anchor_only,
            )
        else:
            deals, summary, compute_usage = self._evaluate_deals(
                genome,
                presets,
                opponent_name=opponent_name,
                opponent_genome=opponent_genome,
            )
        result = self._batch_from_deals(genome, deals, summary, compute_usage)
        if run_tier_b and deals:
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
        anchor_only: bool = False,
    ) -> tuple[tuple[DealEvaluationResult, ...], EvaluationSummary, dict[str, Any]]:
        clean_presets = tuple(dict(preset) for preset in presets)
        if not clean_presets:
            raise ValueError("presets must be non-empty")
        league = self._ensure_league(clean_presets)
        candidate_policy_id = genome.genome_id
        # Select matchup opponents *before* inserting candidate_policy_id so an
        # unplayed 0.5-padded row does not distort the equilibrium mixture.
        if anchor_only:
            selected = tuple(
                name
                for name in self.package.psro_anchor_opponents
                if name != candidate_policy_id
            )
        else:
            selected = league.select_matchup_opponents(
                exclude=(candidate_policy_id,), max_support=3
            )
        if record_in_league and candidate_policy_id not in league.policy_ids:
            league.add_policy(candidate_policy_id)
        if record_in_league:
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
        total_tokens = int(dict(compute_usage.get("total", {})).get("total_tokens", 0))
        n_deals = max(1, len(all_deals))
        tokens_per_deal = total_tokens / float(n_deals)
        wall_time_s_per_deal = (
            sum(float(u.get("wall_time_s_per_deal", 0.0)) * int(u.get("deals", 0)) for u in usages)
            / float(n_deals)
        )
        compute_usage["tokens_per_deal"] = round(tokens_per_deal, 3)
        compute_usage["wall_time_s_per_deal"] = round(wall_time_s_per_deal, 6)
        self.last_compute_usage = compute_usage
        if not all_deals:
            combined = EvaluationSummary.from_deals(()).with_cost_metrics(
                tokens_per_deal=tokens_per_deal,
                wall_time_s_per_deal=wall_time_s_per_deal,
            )
            return (), combined, compute_usage
        combined = EvaluationSummary.from_deals(all_deals).with_cost_metrics(
            tokens_per_deal=tokens_per_deal,
            wall_time_s_per_deal=wall_time_s_per_deal,
        )
        self.last_evaluation = combined
        return tuple(all_deals), combined, compute_usage

    def accept_into_league(
        self,
        genome: HarnessGenome,
        presets: Sequence[Mapping[str, Any]],
    ) -> EvaluationSummary:
        """Inserts an accepted policy into persistent PSRO league support."""
        return self.run_psro_step(genome, presets)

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
        eval_presets: Sequence[Mapping[str, Any]] | None = None,
        steps: int = 4,
        proposer: Any | None = None,
        mutator: Any | None = None,
    ) -> RegretReport:
        clean_presets = tuple(dict(preset) for preset in presets)
        clean_eval = (
            tuple(dict(preset) for preset in eval_presets)
            if eval_presets
            else None
        )
        target_slots = self.effective_target_slots(clean_presets, None)

        def evaluate_profile(genome: HarnessGenome) -> EvaluationSummary:
            return self.run_crossplay(
                genome,
                clean_presets,
                opponent_genome=target_genome,
            )

        evaluate_heldout = None
        if clean_eval is not None:
            def _eval_ho(genome: HarnessGenome) -> EvaluationSummary:
                return self.run_crossplay(
                    genome,
                    clean_eval,
                    opponent_genome=target_genome,
                )
            evaluate_heldout = _eval_ho

        evaluator = UnilateralRegretEvaluator(
            evaluate_profile,
            proposer=proposer,
            mutator=mutator,
            target_slots=target_slots,
            max_mutations=max(1, int(steps)),
        )
        return evaluator.evaluate(
            target_genome, evaluate_heldout=evaluate_heldout
        )


__all__ = ["BenchmarkSuite"]
