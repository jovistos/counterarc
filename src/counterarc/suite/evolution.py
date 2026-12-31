"""High-level CLI/API workflows for cross-play, evolution, ablation, exploit, and NashConv.

Absorbs the workflow assembly out of ``cli.py`` so the CLI stays a thin
``argparse`` dispatch layer (<250 LOC) and every command emits a validated
Pydantic v2 :class:`~counterarc.suite.report.RunReport`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from canonarc.extractors import TokenUsage

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.rung0_gate import Rung0BehavioralGate
from counterarc.archive.store import TraceArchive
from counterarc.core.epistemic_ir import normalize_group_space_mode
from counterarc.core.genome import (
    GenomeSchema,
    HarnessGenome,
    canonical_changed_slots,
    canonical_genome_hash,
    infer_slot_kind,
)
from counterarc.core.llm import LLMClient, build_embedder
from counterarc.league.rotation import RotationMode
from counterarc.optimizers.local_pareto import LocalParetoBackend
from counterarc.optimizers.offline_ope import OfflineTraceEvaluator
from counterarc.optimizers.params_tuner import ParamsTuner
from counterarc.optimizers.protocol import (
    BatchEvalResult,
    OptimizationConfig,
    OptimizationResult,
)
from counterarc.runtime.schema import GEN0_GENOME

from .evaluator import MatchEvaluator
from .package import EnvironmentPackage
from .registry import PluginRegistry
from .report import (
    AblationReport,
    AggregateMetricsPayload,
    AntiCipherSummaryPayload,
    ChampionSummaryPayload,
    CrossplayReport,
    EvolutionReport,
    ExploitabilityReport,
    NashConvReport,
    SealedComparisonPayload,
    infer_split_provenance,
)


@runtime_checkable
class _HasEmbedderId(Protocol):
    embedder_id: str


def usage_dict(usage: Any | None) -> dict[str, Any] | None:
    if usage is None:
        return None
    if isinstance(usage, TokenUsage):
        return {
            "prompt_tokens": int(usage.prompt_tokens),
            "completion_tokens": int(usage.completion_tokens),
            "total_tokens": int(usage.total_tokens),
            "api_calls": int(usage.api_calls),
            "latency_ms": float(usage.latency_ms),
        }
    if isinstance(usage, Mapping):
        return {
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "api_calls": int(usage.get("api_calls", 0)),
            "latency_ms": float(usage.get("latency_ms", 0.0)),
        }
    return None


def embedder_id(embedder: Any | None) -> str | None:
    if embedder is None:
        return None
    if isinstance(embedder, _HasEmbedderId) and str(embedder.embedder_id).strip():
        return str(embedder.embedder_id).strip()
    return None


def resolve_proposer_max_tokens(raw: int | None) -> int | None:
    if raw is None:
        return None
    value = int(raw)
    return None if value <= 0 else value


def parse_target_slots(
    raw: str | None, schema: GenomeSchema
) -> tuple[str, ...] | None:
    if not raw or not str(raw).strip():
        return None
    items = tuple(
        dict.fromkeys(part.strip() for part in str(raw).split(",") if part.strip())
    )
    if not items:
        return None
    unknown = [slot for slot in items if slot not in schema.slots]
    if unknown:
        raise ValueError(
            f"unknown target slot(s) {unknown}; expected subset of {list(schema.slots)}"
        )
    return items


def build_client(
    provider: str,
    model: str | None,
    max_tokens: int | None = None,
    *,
    base_url: str | None = None,
    reasoning_effort: str | None = None,
    timeout: float = 120.0,
) -> LLMClient:
    return LLMClient(
        provider=provider,
        model=model,
        base_url=base_url,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
    )


def build_proposer_client(
    player_client: LLMClient,
    *,
    provider: str,
    model: str | None,
    proposer_provider: str | None = None,
    proposer_model: str | None = None,
    proposer_max_tokens: int | None = None,
    proposer_base_url: str | None = None,
    proposer_reasoning_effort: str | None = None,
) -> LLMClient:
    if not any(
        item is not None
        for item in (
            proposer_provider,
            proposer_model,
            proposer_max_tokens,
            proposer_base_url,
            proposer_reasoning_effort,
        )
    ):
        return player_client
    effective_provider = proposer_provider or provider
    effective_model = (
        proposer_model if proposer_provider else (proposer_model or model)
    )
    return build_client(
        effective_provider,
        effective_model,
        resolve_proposer_max_tokens(proposer_max_tokens),
        base_url=proposer_base_url,
        reasoning_effort=proposer_reasoning_effort,
        timeout=240.0,
    )


def build_suite_embedder(provider: str, embedder_model: str | None) -> Any | None:
    return build_embedder(
        embedder_model,
        default_provider=(
            "lmstudio"
            if provider.strip().lower() in {"lmstudio", "lm-studio"}
            else "openai"
        ),
    )


def _read_genome_metadata(path: Path) -> dict[str, Any]:
    candidate = path / "genome.json"
    if candidate.is_file():
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    ledger = (
        path.parent.parent / "ledger.jsonl" if path.name.startswith("gen_") else None
    )
    if ledger is not None and ledger.is_file():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and str(row.get("candidate_id")) == path.name:
                return row
    return {}


def load_genome(source: str | Path) -> HarnessGenome:
    """Loads ``gen0``, a candidate/archive directory, or a JSON genome file."""
    text = str(source)
    if text.strip().lower() in {
        "gen0",
        "gen-0",
        "seed",
        GEN0_GENOME.genome_id.strip().lower(),
    }:
        return GEN0_GENOME
    path = Path(source)
    if path.is_dir():
        genome_dir = path / "genome" if (path / "genome").is_dir() else path
        slots = {
            item.name: item.read_text(encoding="utf-8")
            for item in sorted(genome_dir.iterdir())
            if item.is_file() and infer_slot_kind(item.name) is not None
        }
        if not slots:
            raise ValueError(f"no genome slots found in {path}")
        metadata = _read_genome_metadata(path)
        return HarnessGenome(
            genome_id=str(metadata.get("genome_id", path.name)),
            generation=int(metadata.get("generation", 0)),
            parent_ids=tuple(str(item) for item in metadata.get("parent_ids", ())),
            slots=slots,
        )
    if not path.is_file():
        raise FileNotFoundError(f"genome source not found: {path}")
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"genome JSON must be an object: {path}")
        if isinstance(payload.get("slots"), Mapping):
            return HarnessGenome.model_validate(payload)
        slots = {
            str(key): str(value)
            for key, value in payload.items()
            if infer_slot_kind(str(key)) is not None and isinstance(value, str)
        }
        if not slots:
            raise ValueError(f"no genome slots in {path}")
        return HarnessGenome(
            genome_id=str(payload.get("genome_id", path.stem)),
            generation=int(payload.get("generation", 0)),
            slots=slots,
        )
    raise ValueError(f"unsupported genome source: {path}")


def resolve_opponent(package: EnvironmentPackage, name: str | None) -> str:
    if name is None or not str(name).strip():
        return package.default_opponent
    clean = str(name).strip()
    if clean in package.opponents:
        return clean
    for key in package.opponents:
        if key.lower() == clean.lower():
            return key
    raise ValueError(
        f"unknown opponent {name!r} for {package.name}; available: "
        f"{', '.join(package.opponents)}"
    )


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


@dataclass(frozen=True)
class SuiteRuntimeOptions:
    """Common execution flags shared across all CLI subcommands."""

    env: str
    seed: int = 0
    provider: str = "stub"
    model: str | None = None
    embedder_model: str | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None
    best_of_n: int = 1
    group_spaces: str = "all"
    disable_claim_updates: bool = False
    concurrency: int = 1
    actor_concurrency: int | None = None
    cost_objective: bool = False
    frontier_mix_tau: float = 0.0
    split: str | None = None
    runs_dir: str = "runs"
    run_id: str = "run"

    def build_client(self) -> LLMClient:
        return build_client(
            self.provider,
            self.model,
            self.max_tokens,
            reasoning_effort=self.reasoning_effort,
        )

    def build_evaluator(
        self,
        package: EnvironmentPackage,
        *,
        client: LLMClient,
        archive: TraceArchive | None = None,
    ) -> MatchEvaluator:
        return MatchEvaluator(
            package,
            client=client,
            embedder=build_suite_embedder(self.provider, self.embedder_model),
            seed=self.seed,
            concurrency=self.concurrency,
            actor_concurrency=self.actor_concurrency,
            best_of_n=self.best_of_n,
            group_space_mode=normalize_group_space_mode(self.group_spaces),
            enable_claim_updates=not bool(self.disable_claim_updates),
            archive=archive,
            cost_objective=bool(self.cost_objective),
            frontier_mix_tau=float(self.frontier_mix_tau),
        )


def default_run_id(command: str, mode: str | None = None) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    tag = mode if command == "evolve" and mode else "crossplay"
    return f"{command}_{tag}_{stamp}"


def run_crossplay_workflow(
    opts: SuiteRuntimeOptions,
    *,
    genome_source: str | Path = "gen0",
    presets_name: str = "train",
    max_presets: int | None = None,
    opponent: str | None = None,
    candidate_policy: str | None = None,
    rotation_mode: RotationMode = "auto",
    output: str | Path | None = None,
) -> CrossplayReport:
    package = PluginRegistry().get(opts.env)
    resolved_candidate = (
        resolve_opponent(package, candidate_policy) if candidate_policy else None
    )
    if rotation_mode == "selfplay" and opponent is None:
        resolved_opponent = resolved_candidate or (
            "counterarc" if "counterarc" in package.opponents else package.default_opponent
        )
    else:
        resolved_opponent = resolve_opponent(package, opponent)
    genome = load_genome(genome_source)
    presets = package.load_presets(presets_name, max_presets, opts.seed)
    if not presets:
        raise ValueError(f"presets {presets_name!r} produced no deals")
    client = opts.build_client()
    suite = opts.build_evaluator(package, client=client)
    summary = suite.run_crossplay(
        genome,
        presets,
        opponent_name=resolved_opponent,
        rotation_mode=rotation_mode,
        candidate_policy_name=resolved_candidate,
    )
    report = CrossplayReport(
        env=opts.env,
        genome_id=resolved_candidate if resolved_candidate is not None else genome.genome_id,
        genome_hash=canonical_genome_hash(genome),
        changed_slots_vs_gen0=(
            []
            if resolved_candidate is not None
            else canonical_changed_slots(genome, GEN0_GENOME)
        ),
        frontier_mix_tau=float(suite.frontier_mix_tau),
        opponent_id=resolved_opponent,
        rotation_mode=str(rotation_mode),
        split=infer_split_provenance(presets_name, opts.split),
        group_spaces=normalize_group_space_mode(opts.group_spaces),
        presets=len(presets),
        provider=client.provider,
        model=client.model,
        reasoning_effort=client.reasoning_effort,
        embedder_model=embedder_id(suite.embedder),
        candidate=AggregateMetricsPayload.model_validate(
            summary.candidate.model_dump(mode="json")
        ),
        opponent=AggregateMetricsPayload.model_validate(
            summary.opponent.model_dump(mode="json")
        ),
        candidate_by_faction={
            str(faction): AggregateMetricsPayload.model_validate(
                aggregate.model_dump(mode="json")
            )
            for faction, aggregate in summary.candidate_by_faction.items()
        },
        mcnemar_p=float(summary.mcnemar_p),
        sign_flip_p=float(summary.sign_flip_p),
        utility_delta_ci=list(summary.utility_delta_ci),
        anti_cipher=AntiCipherSummaryPayload(
            passed=bool(summary.anti_cipher_passed),
            applicable=bool(summary.anti_cipher_applicable),
            score=float(summary.anti_cipher_score),
            violations=list(summary.anti_cipher_violations),
        ),
        tokens_per_deal=float(summary.tokens_per_deal),
        wall_time_s_per_deal=float(summary.wall_time_s_per_deal),
        efficiency_neg_log_tokens=float(summary.efficiency_neg_log_tokens),
        usage=usage_dict(suite.last_compute_usage.get("total"))
        or usage_dict(client.total_usage),
        client_usage=usage_dict(client.total_usage),
        candidate_policy_id=str(resolved_candidate) if resolved_candidate else None,
    )
    if output:
        _write_json(Path(output), report.model_dump(mode="json", exclude_none=False))
    return report


class EvolutionWorkflow:
    """Orchestrates end-to-end Meta-Harness evolution, Rung-0 gating, and holdout sealing."""

    def run(
        self,
        opts: SuiteRuntimeOptions,
        *,
        backend_name: str = "local",
        mode: str = "crossplay",
        opponent: str | None = None,
        presets_name: str = "train",
        max_presets: int | None = None,
        val_presets_name: str | None = None,
        max_val_presets: int | None = None,
        report_presets_name: str | None = None,
        max_report_presets: int | None = None,
        genome_source: str | Path = "gen0",
        generations: int = 1,
        max_metric_calls: int | None = None,
        children_per_gen: int = 1,
        tune_params: bool = False,
        target_slots_raw: str | None = None,
        proposer_provider: str | None = None,
        proposer_model: str | None = None,
        proposer_max_tokens: int | None = None,
        proposer_base_url: str | None = None,
        proposer_reasoning_effort: str | None = None,
    ) -> EvolutionReport:
        package = PluginRegistry().get(opts.env)
        presets = package.load_presets(presets_name, max_presets, opts.seed)
        if not presets:
            raise ValueError(f"presets {presets_name!r} produced no deals")
        resolved_opponent = (
            resolve_opponent(package, opponent) if mode == "crossplay" else None
        )
        val_presets = (
            package.load_presets(val_presets_name, max_val_presets, opts.seed)
            if val_presets_name
            else []
        )
        report_presets = (
            package.load_presets(report_presets_name, max_report_presets, opts.seed)
            if report_presets_name
            else []
        )
        genome = load_genome(genome_source)
        client = opts.build_client()
        if (
            client.is_stub
            and resolved_opponent is not None
            and resolved_opponent.lower() == "a0"
        ):
            raise ValueError(
                "--provider stub cannot be pitted against --opponent a0 "
                "(A0 would receive a stub client)"
            )
        proposer_client = build_proposer_client(
            client,
            provider=opts.provider,
            model=opts.model,
            proposer_provider=proposer_provider,
            proposer_model=proposer_model,
            proposer_max_tokens=proposer_max_tokens,
            proposer_base_url=proposer_base_url,
            proposer_reasoning_effort=proposer_reasoning_effort,
        )
        run_dir = Path(opts.runs_dir) / str(opts.run_id)
        archive = TraceArchive.for_run(run_dir)
        suite = opts.build_evaluator(package, client=client, archive=archive)

        requested_slots = parse_target_slots(target_slots_raw, suite.schema)
        target_slots = suite.effective_target_slots(presets, requested_slots)
        if client.is_stub and target_slots and all(
            suite.schema.slots[s].kind == "markdown"
            for s in target_slots
            if s in suite.schema.slots
        ):
            raise ValueError(
                "evolve --provider stub ignores Markdown prompt slots; "
                "target .py slots instead"
            )

        effective_proposer_max = resolve_proposer_max_tokens(proposer_max_tokens)
        if effective_proposer_max is None:
            player_max = int(client.max_tokens or 0)
            effective_proposer_max = max(16384, player_max)
        proposer = MetaHarnessProposer(
            proposer_client,
            domain_brief=package.domain_brief,
            schema=suite.schema,
            max_tokens=effective_proposer_max,
        )
        backend = self._build_backend(
            backend_name=backend_name,
            mode=mode,
            package=package,
            suite=suite,
            archive=archive,
            proposer=proposer,
            presets=presets,
            opponent=resolved_opponent,
            children_per_gen=children_per_gen,
            tune_params=tune_params,
            seed=opts.seed,
        )
        config = OptimizationConfig(
            generations=generations,
            scenarios=tuple(presets),
            val_scenarios=tuple(val_presets),
            report_scenarios=tuple(report_presets),
            target_slots=target_slots,
            seed=opts.seed,
            archive_root=str(archive.root),
            run_id=opts.run_id,
            max_metric_calls=max_metric_calls,
            concurrency=opts.concurrency,
            metadata={"allow_stub_speech_fallback": bool(client.is_stub)},
        )
        evaluator_fn = self._build_evaluator_fn(
            suite=suite,
            mode=mode,
            opponent=resolved_opponent,
            val_presets=val_presets,
            report_presets=report_presets,
        )
        result: OptimizationResult = backend.optimize(genome, evaluator_fn, config=config)

        if mode == "psro":
            already_in_league = (
                set(suite.league.policy_ids) if suite.league is not None else set()
            )
            for rec in result.pareto_front:
                if (
                    rec.genome.genome_id not in already_in_league
                    and bool(rec.metadata.get("feasible", True))
                ):
                    suite.accept_into_league(rec.genome, presets)
                    already_in_league.add(rec.genome.genome_id)

        sealed_report: SealedComparisonPayload | None = None
        tier_b_verdict: dict[str, Any] | None = None
        sum_c: Any | None = None
        champion_changed = canonical_genome_hash(
            result.champion
        ) != canonical_genome_hash(genome)
        if report_presets and champion_changed:
            deals_sums, sum_c, _u_c = suite.evaluate_deals(
                result.champion, report_presets, opponent_name=resolved_opponent
            )
            deals_c = tuple(item.deal for item in deals_sums)
            tier_b_verdict = suite.run_anti_cipher_tier_b(
                deals_c, genome=result.champion
            )
            comparison = suite.compare_genomes(
                result.champion,
                genome,
                report_presets,
                opponent_name=resolved_opponent,
            )
            sealed_dict = comparison.model_dump(mode="json")
            sealed_dict["reference_baseline"] = genome.genome_id
            sealed_dict["candidate"] = sum_c.candidate.model_dump(mode="json")
            sealed_dict["candidate_by_faction"] = {
                str(faction): agg.model_dump(mode="json")
                for faction, agg in sum_c.candidate_by_faction.items()
            }
            sealed_dict["opponent"] = sum_c.opponent.model_dump(mode="json")
            sealed_dict["opponent_by_faction"] = {
                str(faction): agg.model_dump(mode="json")
                for faction, agg in sum_c.opponent_by_faction.items()
            }
            sealed_dict["anti_cipher_passed"] = bool(sum_c.anti_cipher_passed)
            sealed_report = SealedComparisonPayload.model_validate(sealed_dict)

        split = (
            "sealed_report"
            if (report_presets and champion_changed)
            else infer_split_provenance(presets_name, opts.split)
        )
        champion_path = _write_json(
            run_dir / "champion.json", result.champion.model_dump()
        )
        anti_cipher = AntiCipherSummaryPayload(
            passed=(
                bool(sum_c.anti_cipher_passed)
                if sum_c is not None
                else bool(result.best.metadata.get("anti_cipher_passed", True))
            )
            and (tier_b_verdict is None or bool(tier_b_verdict.get("passed", True))),
            applicable=(
                bool(sum_c.anti_cipher_applicable) if sum_c is not None else True
            ),
            score=float(sum_c.anti_cipher_score) if sum_c is not None else 1.0,
            violations=(
                list(sum_c.anti_cipher_violations) if sum_c is not None else []
            ),
            tier_b=tier_b_verdict,
        )
        report = EvolutionReport(
            env=opts.env,
            backend=backend_name,
            mode=mode,
            opponent=(
                AggregateMetricsPayload.model_validate(
                    sum_c.opponent.model_dump(mode="json")
                )
                if sum_c is not None
                else resolved_opponent
            ),
            opponent_id=resolved_opponent,
            provider=client.provider,
            model=client.model,
            reasoning_effort=client.reasoning_effort,
            embedder_model=embedder_id(suite.embedder),
            split=split,
            presets=(
                len(report_presets)
                if (report_presets and champion_changed)
                else len(presets)
            ),
            no_improvement_over_baseline=not champion_changed,
            genome_id=result.champion.genome_id,
            genome_hash=canonical_genome_hash(result.champion),
            changed_slots_vs_gen0=canonical_changed_slots(result.champion, GEN0_GENOME),
            group_spaces=normalize_group_space_mode(opts.group_spaces),
            generations=result.generations_completed,
            pareto_size=len(result.pareto_front),
            history_size=len(result.history),
            race_rejections=int(result.metadata.get("race_rejections", 0)),
            champion=ChampionSummaryPayload.model_validate(
                result.best.model_dump(mode="json")
            ),
            archive=str(archive.root),
            run_dir=str(run_dir),
            champion_path=str(champion_path),
            objectives=dict(result.best.objective_scores),
            target_slots=list(target_slots),
            anti_cipher=anti_cipher,
            sealed_report=sealed_report,
            candidate=(
                AggregateMetricsPayload.model_validate(
                    sum_c.candidate.model_dump(mode="json")
                )
                if sum_c is not None
                else None
            ),
            candidate_by_faction=(
                {
                    str(faction): AggregateMetricsPayload.model_validate(
                        agg.model_dump(mode="json")
                    )
                    for faction, agg in sum_c.candidate_by_faction.items()
                }
                if sum_c is not None
                else None
            ),
            opponent_by_faction=(
                {
                    str(faction): AggregateMetricsPayload.model_validate(
                        agg.model_dump(mode="json")
                    )
                    for faction, agg in sum_c.opponent_by_faction.items()
                }
                if sum_c is not None
                else None
            ),
            proposer={
                "provider": proposer_client.provider,
                "model": proposer_client.model,
                "reasoning_effort": proposer_client.reasoning_effort,
                "target_slots": list(target_slots),
                "usage": usage_dict(proposer_client.usage_by_stage.get("proposal")),
            },
            tokens_per_deal=float(suite.last_compute_usage.get("tokens_per_deal", 0.0)),
            wall_time_s_per_deal=float(
                suite.last_compute_usage.get("wall_time_s_per_deal", 0.0)
            ),
            usage=usage_dict(client.total_usage),
            last_evaluation_usage=usage_dict(suite.last_compute_usage.get("total")),
        )
        _write_json(run_dir / "result.json", report.model_dump(mode="json"))
        return report

    @staticmethod
    def _build_backend(
        *,
        backend_name: str,
        mode: str,
        package: EnvironmentPackage,
        suite: MatchEvaluator,
        archive: TraceArchive,
        proposer: MetaHarnessProposer,
        presets: Sequence[Mapping[str, Any]],
        opponent: str | None,
        children_per_gen: int,
        tune_params: bool,
        seed: int,
    ) -> Any:
        if backend_name == "gepa":
            from counterarc.optimizers.gepa_backend import GepaEvolutionBackend

            return GepaEvolutionBackend(proposer, archive=archive, schema=suite.schema)

        def _rung0_validate(
            parent_genome: HarnessGenome, candidate: HarnessGenome
        ) -> bool:
            gate = Rung0BehavioralGate(
                schema=suite.schema,
                payload_bank=archive.read_payload_bank(),
            )
            return gate.check(
                parent_genome,
                candidate,
                seen_hashes=archive.seen_hashes(),
            ).passed

        params_tuner_fn = None
        if tune_params:

            def _tune_params(
                parent_genome: HarnessGenome,
                slots: Sequence[str],
                generation: int,
            ) -> HarnessGenome | None:
                ope = OfflineTraceEvaluator.from_payload_bank(
                    archive.read_payload_bank(),
                    schema=suite.schema,
                )
                active_ope = ope.active_slots()
                tuned_slots = tuple(s for s in slots if s in active_ope)
                if not tuned_slots:
                    return None
                tuner = ParamsTuner(schema=suite.schema, seed=seed + generation)
                tuning = tuner.tune(
                    parent_genome,
                    ope,
                    target_slots=tuned_slots,
                    lhs_samples=8,
                    cma_generations=3,
                    top_k=3,
                )
                for elite in tuning.elites:
                    if elite.genome.genome_hash != parent_genome.genome_hash:
                        return elite.genome
                return None

            params_tuner_fn = _tune_params

        inserted_psro_ids: set[str] = set()

        def _race_child(
            candidate: HarnessGenome,
            incumbent: HarnessGenome,
            scenarios: Sequence[Any],
        ) -> Any:
            prefix_stages = tuple(m for m in (4, 8, 16) if m < len(scenarios))
            if not prefix_stages:
                return None
            race_opp = (
                opponent
                if mode == "crossplay"
                else (
                    package.psro_anchor_opponents[0]
                    if package.psro_anchor_opponents
                    else package.default_opponent
                )
            )
            return suite.race_against_incumbent(
                candidate,
                incumbent,
                scenarios,
                opponent_name=race_opp,
                schedule=prefix_stages,
                early_stop_only=True,
            )

        def _on_generation_end(
            _generation: int,
            frontier: Sequence[Any],
            _history: Sequence[Any],
        ) -> None:
            if mode != "psro":
                return
            for rec in frontier:
                gid = rec.genome.genome_id
                if gid in inserted_psro_ids:
                    continue
                if bool(rec.metadata.get("feasible", True)):
                    suite.accept_into_league(rec.genome, presets)
                    inserted_psro_ids.add(gid)

        return LocalParetoBackend(
            proposer,
            archive=archive,
            schema=suite.schema,
            children_per_gen=max(1, min(4, int(children_per_gen))),
            rung0_validator=_rung0_validate,
            params_tuner_fn=params_tuner_fn,
            race_fn=_race_child,
            on_generation_end=_on_generation_end if mode == "psro" else None,
            seed=seed,
        )

    @staticmethod
    def _build_evaluator_fn(
        *,
        suite: MatchEvaluator,
        mode: str,
        opponent: str | None,
        val_presets: Sequence[Mapping[str, Any]],
        report_presets: Sequence[Mapping[str, Any]],
    ) -> Any:
        holdout_ids = {
            json.dumps(dict(p), sort_keys=True, default=str)
            for p in (*val_presets, *report_presets)
        }

        def evaluator(candidate: HarnessGenome, scenarios: Sequence[Any]) -> BatchEvalResult:
            is_holdout = bool(scenarios) and all(
                json.dumps(dict(s), sort_keys=True, default=str) in holdout_ids
                for s in scenarios
                if isinstance(s, Mapping)
            )
            if mode == "psro":
                stationary = suite.evaluate_batch(
                    candidate,
                    scenarios,
                    mode="psro",
                    record_in_league=False,
                    run_tier_b=is_holdout,
                    anchor_only=True,
                )
                league_has_evolved = bool(
                    suite.league is not None
                    and any(
                        pid not in suite.package.psro_anchor_opponents
                        for pid in suite.league.policy_ids
                    )
                )
                if league_has_evolved and not is_holdout:
                    league_eval = suite.evaluate_batch(
                        candidate,
                        scenarios,
                        mode="psro",
                        record_in_league=False,
                        run_tier_b=False,
                        anchor_only=False,
                    )
                    merged_meta = dict(stationary.metadata)
                    merged_meta["psro_league_score"] = float(league_eval.primary_score)
                    merged_meta["psro_league_objectives"] = dict(
                        league_eval.aggregate_objectives
                    )
                    return BatchEvalResult(
                        genome_id=stationary.genome_id,
                        scenarios=stationary.scenarios,
                        aggregate_objectives=stationary.aggregate_objectives,
                        primary_score=stationary.primary_score,
                        metrics_by_faction=stationary.metrics_by_faction,
                        worlds=stationary.worlds,
                        metadata=merged_meta,
                        compute_usage=stationary.compute_usage,
                    )
                return stationary
            return suite.evaluate_batch(
                candidate,
                scenarios,
                mode=mode,
                opponent_name=opponent,
                record_in_league=False,
                run_tier_b=is_holdout,
            )

        return evaluator


def run_exploit_workflow(
    opts: SuiteRuntimeOptions,
    *,
    target_source: str | Path,
    presets_name: str = "train",
    max_presets: int | None = None,
    eval_presets_name: str | None = None,
    max_eval_presets: int | None = None,
    steps: int = 2,
    proposer_provider: str | None = None,
    proposer_model: str | None = None,
    proposer_max_tokens: int | None = None,
    proposer_base_url: str | None = None,
    proposer_reasoning_effort: str | None = None,
) -> ExploitabilityReport:
    package = PluginRegistry().get(opts.env)
    target = load_genome(target_source)
    presets = package.load_presets(presets_name, max_presets, opts.seed)
    if not presets:
        raise ValueError(f"presets {presets_name!r} produced no deals")
    client = opts.build_client()
    proposer_client = build_proposer_client(
        client,
        provider=opts.provider,
        model=opts.model,
        proposer_provider=proposer_provider,
        proposer_model=proposer_model,
        proposer_max_tokens=proposer_max_tokens,
        proposer_base_url=proposer_base_url,
        proposer_reasoning_effort=proposer_reasoning_effort,
    )
    run_dir = Path(opts.runs_dir) / str(opts.run_id)
    archive = TraceArchive.for_run(run_dir)
    suite = opts.build_evaluator(package, client=client, archive=archive)
    effective_max = resolve_proposer_max_tokens(proposer_max_tokens)
    if effective_max is None:
        effective_max = max(16384, int(client.max_tokens or 0))
    proposer = MetaHarnessProposer(
        proposer_client,
        domain_brief=package.domain_brief,
        schema=suite.schema,
        max_tokens=effective_max,
    )
    eval_presets = (
        package.load_presets(eval_presets_name, max_eval_presets, opts.seed)
        if eval_presets_name
        else None
    )
    regret = suite.run_exploitability(
        target,
        presets,
        eval_presets=eval_presets,
        steps=steps,
        proposer=proposer,
    )
    best_genome = regret.best_response_genome or target
    best_path = _write_json(run_dir / "best_response.json", best_genome.model_dump())
    report = ExploitabilityReport(
        env=opts.env,
        target_genome_id=target.genome_id,
        genome_hash=canonical_genome_hash(target),
        split=infer_split_provenance(eval_presets_name or presets_name, opts.split),
        group_spaces=normalize_group_space_mode(opts.group_spaces),
        steps=steps,
        run_dir=str(run_dir),
        best_response_path=str(best_path),
        usage=usage_dict(client.total_usage),
        **regret.model_dump(mode="json"),
    )
    _write_json(run_dir / "result.json", report.model_dump(mode="json"))
    return report


def run_ablate_workflow(
    opts: SuiteRuntimeOptions,
    *,
    champion_source: str | Path,
    baseline_source: str | Path = "gen0",
    opponent: str | None = None,
    presets_name: str = "report",
    max_presets: int | None = None,
    output: str | Path | None = None,
) -> AblationReport:
    package = PluginRegistry().get(opts.env)
    resolved_opponent = resolve_opponent(package, opponent)
    champion = load_genome(champion_source)
    baseline = load_genome(baseline_source)
    presets = package.load_presets(presets_name, max_presets, opts.seed)
    if not presets:
        raise ValueError(f"presets {presets_name!r} produced no deals")
    client = opts.build_client()
    suite = opts.build_evaluator(package, client=client)
    raw = suite.run_ablation(champion, baseline, presets, opponent_name=resolved_opponent)
    report = AblationReport(
        env=opts.env,
        genome_id=champion.genome_id,
        genome_hash=canonical_genome_hash(champion),
        changed_slots_vs_gen0=canonical_changed_slots(champion, GEN0_GENOME),
        opponent=resolved_opponent,
        split=infer_split_provenance(presets_name, opts.split),
        presets=len(presets),
        provider=client.provider,
        group_spaces=normalize_group_space_mode(opts.group_spaces),
        usage=usage_dict(client.total_usage),
        **raw,
    )
    if output:
        _write_json(Path(output), report.model_dump(mode="json"))
    return report


def run_nash_conv_workflow(
    opts: SuiteRuntimeOptions,
    *,
    genome_source: str | Path = "gen0",
    presets_name: str | None = None,
    allowed_raise_num: int | None = None,
    output: str | Path | None = None,
) -> NashConvReport:
    package = PluginRegistry().get(opts.env)
    genome = load_genome(genome_source)
    client = opts.build_client()
    suite = opts.build_evaluator(package, client=client)
    small_blind = 1
    big_blind = 2
    raise_amount = 2
    eff_raises = 2
    if presets_name:
        variant_presets = package.load_presets(presets_name, 1, opts.seed)
        if variant_presets:
            sample = variant_presets[0]
            small_blind = int(sample.get("small_blind", small_blind))
            big_blind = int(sample.get("big_blind", big_blind))
            raise_amount = int(sample.get("raise_amount", raise_amount))
            eff_raises = int(sample.get("allowed_raise_num", eff_raises))
    if allowed_raise_num is not None:
        eff_raises = int(allowed_raise_num)
    result = suite.run_exact_nash_conv(
        genome,
        small_blind=small_blind,
        big_blind=big_blind,
        raise_amount=raise_amount,
        allowed_raise_num=eff_raises,
    )
    report = NashConvReport(
        genome_id=genome.genome_id,
        genome_hash=canonical_genome_hash(genome),
        changed_slots_vs_gen0=canonical_changed_slots(genome, GEN0_GENOME),
        frontier_mix_tau=float(suite.frontier_mix_tau),
        provider=client.provider,
        **result,
    )
    if output:
        _write_json(Path(output), report.model_dump(mode="json"))
    return report


def inspect_archive_workflow(run_path: str | Path) -> dict[str, Any]:
    path = Path(run_path)
    archive_path = path / "archive" if (path / "archive").is_dir() else path
    archive = TraceArchive(archive_path)
    return {
        "command": "inspect-archive",
        "archive": str(archive.root),
        "ledger": archive.ledger(),
        "pareto_elites": archive.list_pareto_elites(limit=10),
        "metagame": archive.read_metagame_state(),
    }


__all__ = [
    "EvolutionWorkflow",
    "SuiteRuntimeOptions",
    "build_client",
    "build_proposer_client",
    "build_suite_embedder",
    "default_run_id",
    "embedder_id",
    "inspect_archive_workflow",
    "load_genome",
    "parse_target_slots",
    "resolve_opponent",
    "resolve_proposer_max_tokens",
    "run_ablate_workflow",
    "run_crossplay_workflow",
    "run_exploit_workflow",
    "run_nash_conv_workflow",
    "usage_dict",
]
