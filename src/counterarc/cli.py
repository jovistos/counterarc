"""Command-line entrypoints for CounterArc v2."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from canonarc.extractors import TokenUsage

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.rung0_gate import canonical_changed_slots, canonical_genome_hash
from counterarc.archive.store import TraceArchive
from counterarc.core.epistemic_ir import normalize_group_space_mode
from counterarc.core.genome_schema import (
    GEN0_GENOME,
    GenomeSchema,
    HarnessGenome,
)
from counterarc.core.llm import LLMClient, build_embedder
from counterarc.optimizers.local_pareto import LocalParetoBackend
from counterarc.optimizers.protocol import OptimizationConfig, OptimizationResult
from counterarc.suite.harness import BenchmarkSuite
from counterarc.suite.package import EnvironmentPackage
from counterarc.suite.registry import PluginRegistry
from counterarc.suite.report import (
    REPORT_SCHEMA_VERSION,
    build_report,
    infer_split_provenance,
)

_JSON = json.dumps


def _usage_dict(usage: Any | None) -> dict[str, Any] | None:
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


def _build_client(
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


def _resolve_proposer_max_tokens(raw: int | None) -> int | None:
    if raw is None:
        return None
    value = int(raw)
    return None if value <= 0 else value


def _embedder_id(embedder: Any | None) -> str | None:
    if embedder is None:
        return None
    try:
        value = embedder.embedder_id
    except AttributeError:
        return None
    return str(value) if value is not None else None


def _build_proposer_client(args: argparse.Namespace, player_client: LLMClient) -> LLMClient:
    try:
        proposer_effort = args.proposer_reasoning_effort
    except AttributeError:
        proposer_effort = None
    if not any(
        item is not None
        for item in (
            args.proposer_provider,
            args.proposer_model,
            args.proposer_max_tokens,
            args.proposer_base_url,
            proposer_effort,
        )
    ):
        return player_client
    effective_provider = args.proposer_provider or args.provider
    effective_model = args.proposer_model if args.proposer_provider else (
        args.proposer_model or args.model
    )
    return _build_client(
        effective_provider,
        effective_model,
        _resolve_proposer_max_tokens(args.proposer_max_tokens),
        base_url=args.proposer_base_url,
        reasoning_effort=proposer_effort,
        timeout=240.0,
    )


def _parse_target_slots(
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


def _build_embedder(provider: str, embedder_model: str | None) -> Any | None:
    return build_embedder(
        embedder_model,
        default_provider=(
            "lmstudio"
            if provider.strip().lower() in {"lmstudio", "lm-studio"}
            else "openai"
        ),
    )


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
            if item.is_file() and item.suffix in {".py", ".md"}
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
            return HarnessGenome.from_dict(payload)
        slots = {
            str(key): str(value)
            for key, value in payload.items()
            if str(key).endswith((".py", ".md")) and isinstance(value, str)
        }
        if not slots:
            raise ValueError(f"no genome slots in {path}")
        return HarnessGenome(
            genome_id=str(payload.get("genome_id", path.stem)),
            generation=int(payload.get("generation", 0)),
            slots=slots,
        )
    raise ValueError(f"unsupported genome source: {path}")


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


def _run_dir(base: str | Path, run_id: str) -> Path:
    return Path(base) / str(run_id)


def _write_result(run_dir: Path, payload: Mapping[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / "result.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return target


def _resolve_package(args: argparse.Namespace) -> EnvironmentPackage:
    return PluginRegistry().get(args.env)


def _resolve_opponent(package: EnvironmentPackage, name: str | None) -> str:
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


def _presets_for(
    package: EnvironmentPackage, args: argparse.Namespace
) -> list[dict[str, Any]]:
    presets = package.load_presets(
        args.presets,
        args.max_presets,
        args.seed,
    )
    if not presets:
        raise ValueError(f"presets {args.presets!r} produced no deals")
    return presets


def _changed_slots_vs_gen0(genome: HarnessGenome) -> list[str]:
    return canonical_changed_slots(genome, GEN0_GENOME)


def _build_suite(
    package: EnvironmentPackage,
    args: argparse.Namespace,
    *,
    client: LLMClient,
    embedder: Any | None,
    archive: TraceArchive | None = None,
    frontier_mix_tau: float | None = None,
) -> BenchmarkSuite:
    if frontier_mix_tau is None:
        try:
            effective_tau = float(args.frontier_mix_tau)
        except AttributeError:
            effective_tau = 0.0
    else:
        effective_tau = float(frontier_mix_tau)
    return BenchmarkSuite(
        package,
        client=client,
        embedder=embedder,
        seed=args.seed,
        concurrency=args.concurrency,
        actor_concurrency=args.actor_concurrency,
        best_of_n=args.best_of_n,
        group_space_mode=normalize_group_space_mode(args.group_spaces),
        enable_claim_updates=not bool(args.disable_claim_updates),
        archive=archive,
        cost_objective=bool(args.cost_objective),
        frontier_mix_tau=effective_tau,
    )


def _summary_payload(summary: Any, *, suite: BenchmarkSuite, client: LLMClient) -> dict[str, Any]:
    return {
        "candidate": summary.candidate.as_dict(),
        "opponent": summary.opponent.as_dict(),
        "candidate_by_faction": {
            str(faction): aggregate.as_dict()
            for faction, aggregate in summary.candidate_by_faction.items()
        },
        "mcnemar_p": float(summary.mcnemar_p),
        "sign_flip_p": float(summary.sign_flip_p),
        "utility_delta_ci": list(summary.utility_delta_ci),
        "anti_cipher": {
            "passed": bool(summary.anti_cipher_passed),
            "applicable": bool(summary.anti_cipher_applicable),
            "score": float(summary.anti_cipher_score),
            "violations": list(summary.anti_cipher_violations),
        },
        "tokens_per_deal": float(summary.tokens_per_deal),
        "wall_time_s_per_deal": float(summary.wall_time_s_per_deal),
        "efficiency_neg_log_tokens": float(summary.efficiency_neg_log_tokens),
        "usage": _usage_dict(suite.last_compute_usage.get("total"))
        or _usage_dict(client.total_usage),
        "client_usage": _usage_dict(client.total_usage),
    }


# -- Commands -----------------------------------------------------------
def _cmd_crossplay(args: argparse.Namespace) -> int:
    registry = PluginRegistry()
    package = registry.get(args.env)
    try:
        raw_candidate_policy = args.candidate_policy
    except AttributeError:
        raw_candidate_policy = None
    candidate_policy = (
        _resolve_opponent(package, raw_candidate_policy)
        if raw_candidate_policy
        else None
    )
    try:
        rotation_mode = args.rotation_mode
    except AttributeError:
        rotation_mode = "auto"
    if rotation_mode == "selfplay" and args.opponent is None:
        opponent = candidate_policy or (
            "gen0" if "gen0" in package.opponents else package.default_opponent
        )
    else:
        opponent = _resolve_opponent(package, args.opponent)
    genome = load_genome(args.genome)
    presets = _presets_for(package, args)
    client = _build_client(
        args.provider,
        args.model,
        args.max_tokens,
        reasoning_effort=args.reasoning_effort,
    )
    suite = _build_suite(
        package,
        args,
        client=client,
        embedder=_build_embedder(args.provider, args.embedder_model),
        frontier_mix_tau=float(args.frontier_mix_tau),
    )
    summary = suite.run_crossplay(
        genome,
        presets,
        opponent_name=opponent,
        rotation_mode=rotation_mode,
        candidate_policy_name=candidate_policy,
    )
    split = infer_split_provenance(args.presets, args.split)
    payload: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "command": "crossplay",
        "env": args.env,
        "genome_id": candidate_policy if candidate_policy is not None else genome.genome_id,
        "genome_hash": canonical_genome_hash(genome),
        "changed_slots_vs_gen0": [] if candidate_policy is not None else _changed_slots_vs_gen0(genome),
        "frontier_mix_tau": float(suite.frontier_mix_tau),
        "opponent_id": opponent,
        "rotation_mode": str(rotation_mode),
        "split": split,
        "group_spaces": normalize_group_space_mode(args.group_spaces),
        "presets": len(presets),
        "provider": client.provider,
        "model": client.model,
        "reasoning_effort": client.reasoning_effort,
        "embedder_model": _embedder_id(suite.embedder),
        **_summary_payload(summary, suite=suite, client=client),
    }
    if candidate_policy is not None:
        payload["candidate_policy_id"] = str(candidate_policy)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(_JSON(payload, indent=2, sort_keys=True))
    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    package = _resolve_package(args)
    presets = _presets_for(package, args)
    opponent = (
        _resolve_opponent(package, args.opponent)
        if args.mode == "crossplay"
        else None
    )
    val_presets: list[dict[str, Any]] = []
    if args.val_presets:
        val_presets = package.load_presets(
            args.val_presets, args.max_val_presets, args.seed
        )
    report_presets: list[dict[str, Any]] = []
    if args.report_presets:
        report_presets = package.load_presets(
            args.report_presets, args.max_report_presets, args.seed
        )
    genome = load_genome(args.genome)
    client = _build_client(
        args.provider,
        args.model,
        args.max_tokens,
        reasoning_effort=args.reasoning_effort,
    )
    if client.is_stub and opponent is not None and str(opponent).lower() == "a0":
        raise ValueError(
            "--provider stub cannot be pitted against --opponent a0 (A0 would receive a stub client)"
        )
    proposer_client = _build_proposer_client(args, client)
    run_dir = _run_dir(args.runs_dir, args.run_id)
    archive = TraceArchive.for_run(run_dir)
    suite = _build_suite(
        package,
        args,
        client=client,
        embedder=_build_embedder(args.provider, args.embedder_model),
        archive=archive,
    )
    requested_slots = _parse_target_slots(args.target_slots, suite.schema)
    target_slots = suite.effective_target_slots(presets, requested_slots)
    if client.is_stub and target_slots and all(s.endswith(".md") for s in target_slots):
        raise ValueError(
            "evolve --provider stub ignores Markdown prompt slots; target .py slots instead"
        )
    proposer_max_tokens = _resolve_proposer_max_tokens(args.proposer_max_tokens)
    if proposer_max_tokens is None:
        player_max = int(client.max_tokens or 0)
        proposer_max_tokens = max(16384, player_max)
    proposer = MetaHarnessProposer(
        proposer_client,
        archive=archive,
        domain_brief=package.domain_brief,
        schema=suite.schema,
        max_tokens=proposer_max_tokens,
    )
    backend: Any
    if args.backend == "gepa":
        from counterarc.optimizers.gepa_backend import GepaEvolutionBackend

        backend = GepaEvolutionBackend(
            proposer, archive=archive, schema=suite.schema
        )
    else:
        from counterarc.archive.rung0_gate import Rung0BehavioralGate

        def _rung0_validate(candidate: HarnessGenome) -> bool:
            gate = Rung0BehavioralGate(
                schema=suite.schema,
                payload_bank=archive.read_payload_bank(),
            )
            return gate.check(genome, candidate).passed

        params_tuner_fn = None
        if bool(args.tune_params):
            from counterarc.optimizers.offline_ope import OfflineTraceEvaluator
            from counterarc.optimizers.params_tuner import ParamsTuner

            def _tune_params(
                parent_genome: HarnessGenome,
                slots: Sequence[str],
                generation: int,
            ) -> HarnessGenome | None:
                ope = OfflineTraceEvaluator.from_payload_bank(
                    archive.read_payload_bank()
                )
                active_ope = ope.active_slots()
                tuned_slots = tuple(s for s in slots if s in active_ope)
                if not tuned_slots:
                    return None
                tuner = ParamsTuner(schema=suite.schema, seed=args.seed + generation)
                tuning = tuner.tune(
                    parent_genome,
                    ope,
                    target_slots=tuned_slots,
                    lhs_samples=8,
                    cma_generations=3,
                    top_k=3,
                )
                for elite in tuning.elites:
                    if elite.genome.content_hash() != parent_genome.content_hash():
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
                if args.mode == "crossplay"
                else (
                    package.psro_anchor_opponents[0]
                    if package.psro_anchor_opponents
                    else package.default_opponent
                )
            )
            return suite.race_against_incumbent(
                candidate,
                incumbent,
                scenarios,  # type: ignore[arg-type]
                opponent_name=race_opp,
                schedule=prefix_stages,
                early_stop_only=True,
            )

        def _on_generation_end(
            _generation: int,
            frontier: Sequence[Any],
            _history: Sequence[Any],
        ) -> None:
            if args.mode != "psro":
                return
            for rec in frontier:
                gid = rec.genome.genome_id
                if gid in inserted_psro_ids:
                    continue
                if bool(rec.metadata.get("feasible", True)):
                    suite.accept_into_league(rec.genome, presets)
                    inserted_psro_ids.add(gid)

        backend = LocalParetoBackend(
            proposer,
            archive=archive,
            schema=suite.schema,
            children_per_gen=max(1, min(4, int(args.children_per_gen))),
            rung0_validator=_rung0_validate,
            params_tuner_fn=params_tuner_fn,
            race_fn=_race_child,
            on_generation_end=_on_generation_end if args.mode == "psro" else None,
            seed=args.seed,
        )
    config = OptimizationConfig(
        generations=args.generations,
        scenarios=tuple(presets),
        val_scenarios=tuple(val_presets),
        report_scenarios=tuple(report_presets),
        target_slots=target_slots,
        seed=args.seed,
        archive_root=str(archive.root),
        run_id=args.run_id,
        max_metric_calls=args.max_metric_calls,
        concurrency=args.concurrency,
        metadata={"allow_stub_speech_fallback": bool(client.is_stub)},
    )
    val_id_set = {
        json.dumps(dict(p), sort_keys=True, default=str) for p in val_presets
    }
    report_id_set = {
        json.dumps(dict(p), sort_keys=True, default=str) for p in report_presets
    }

    def evaluator(candidate: HarnessGenome, scenarios: Sequence[Any]) -> Any:
        is_holdout = bool(scenarios) and all(
            json.dumps(dict(s), sort_keys=True, default=str) in (val_id_set | report_id_set)
            for s in scenarios
            if isinstance(s, Mapping)
        )
        if args.mode == "psro":
            # Score Pareto objectives on the stationary frozen anchor pool so
            # Gen-0 and Gen-t scores remain directly comparable; when the
            # league has expanded with evolved survivors, also run a matchup
            # against the live equilibrium mixture for PSRO diagnostics.
            stationary = suite.evaluate_batch(
                candidate,
                scenarios,  # type: ignore[arg-type]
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
                    scenarios,  # type: ignore[arg-type]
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
                from counterarc.optimizers.protocol import BatchEvalResult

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
            scenarios,  # type: ignore[arg-type]
            mode=args.mode,
            opponent_name=opponent,
            record_in_league=False,
            run_tier_b=is_holdout,
        )

    result: OptimizationResult = backend.optimize(genome, evaluator, config=config)
    if args.mode == "psro":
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
    sealed_report: dict[str, Any] | None = None
    tier_b_verdict: dict[str, Any] | None = None
    sum_c: Any | None = None
    champion_changed = canonical_genome_hash(result.champion) != canonical_genome_hash(
        genome
    )
    no_improvement_over_baseline = not champion_changed
    if report_presets and champion_changed:
        deals_c, sum_c, _u_c = suite._evaluate_deals(
            result.champion, report_presets, opponent_name=opponent
        )
        tier_b_verdict = suite.run_anti_cipher_tier_b(
            deals_c, genome=result.champion
        )
        comparison = suite.compare_genomes(
            result.champion,
            genome,
            report_presets,
            opponent_name=opponent,
        )
        sealed_report = comparison.as_dict()
        sealed_report["reference_baseline"] = genome.genome_id
        sealed_report["candidate"] = sum_c.candidate.as_dict()
        sealed_report["candidate_by_faction"] = {
            str(faction): agg.as_dict()
            for faction, agg in sum_c.candidate_by_faction.items()
        }
        sealed_report["opponent"] = sum_c.opponent.as_dict()
        sealed_report["opponent_by_faction"] = {
            str(faction): agg.as_dict()
            for faction, agg in sum_c.opponent_by_faction.items()
        }
        sealed_report["anti_cipher_passed"] = bool(sum_c.anti_cipher_passed)
    split = (
        "sealed_report"
        if (report_presets and champion_changed)
        else infer_split_provenance(args.presets, args.split)
    )
    champion_path = run_dir / "champion.json"
    champion_path.parent.mkdir(parents=True, exist_ok=True)
    champion_path.write_text(
        json.dumps(result.champion.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    anti_cipher_payload: dict[str, Any] = {
        "passed": (
            bool(sum_c.anti_cipher_passed)
            if sum_c is not None
            else bool(result.best.metadata.get("anti_cipher_passed", True))
        )
        and (tier_b_verdict is None or bool(tier_b_verdict.get("passed", True))),
        "applicable": (
            bool(sum_c.anti_cipher_applicable) if sum_c is not None else True
        ),
        "score": float(sum_c.anti_cipher_score) if sum_c is not None else 1.0,
        "violations": list(sum_c.anti_cipher_violations) if sum_c is not None else [],
        "tier_b": tier_b_verdict,
    }
    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "command": "evolve",
        "env": args.env,
        "backend": args.backend,
        "mode": args.mode,
        "opponent": sum_c.opponent.as_dict() if sum_c is not None else opponent,
        "opponent_id": opponent,
        "provider": client.provider,
        "model": client.model,
        "reasoning_effort": client.reasoning_effort,
        "embedder_model": _embedder_id(suite.embedder),
        "split": split,
        "presets": (
            len(report_presets)
            if (report_presets and champion_changed)
            else len(presets)
        ),
        "no_improvement_over_baseline": no_improvement_over_baseline,
        "genome_id": result.champion.genome_id,
        "genome_hash": canonical_genome_hash(result.champion),
        "changed_slots_vs_gen0": _changed_slots_vs_gen0(result.champion),
        "group_spaces": normalize_group_space_mode(args.group_spaces),
        "generations": result.generations_completed,
        "pareto_size": len(result.pareto_front),
        "history_size": len(result.history),
        "race_rejections": int(result.metadata.get("race_rejections", 0)),
        "champion": result.best.as_dict(),
        "archive": str(archive.root),
        "run_dir": str(run_dir),
        "champion_path": str(champion_path),
        "objectives": dict(result.best.objective_scores),
        "target_slots": list(target_slots),
        "anti_cipher": anti_cipher_payload,
        "sealed_report": sealed_report,
        "candidate": sum_c.candidate.as_dict() if sum_c is not None else None,
        "candidate_by_faction": (
            {
                str(faction): agg.as_dict()
                for faction, agg in sum_c.candidate_by_faction.items()
            }
            if sum_c is not None
            else None
        ),
        "opponent_by_faction": (
            {
                str(faction): agg.as_dict()
                for faction, agg in sum_c.opponent_by_faction.items()
            }
            if sum_c is not None
            else None
        ),
        "proposer": {
            "provider": proposer_client.provider,
            "model": proposer_client.model,
            "reasoning_effort": proposer_client.reasoning_effort,
            "target_slots": list(target_slots),
            "usage": _usage_dict(proposer_client.usage_by_stage.get("proposal")),
        },
        "tokens_per_deal": float(suite.last_compute_usage.get("tokens_per_deal", 0.0)),
        "wall_time_s_per_deal": float(
            suite.last_compute_usage.get("wall_time_s_per_deal", 0.0)
        ),
        "usage": _usage_dict(client.total_usage),
        "last_evaluation_usage": _usage_dict(
            suite.last_compute_usage.get("total")
        ),
    }
    _write_result(run_dir, payload)
    print(_JSON(payload, indent=2, sort_keys=True))
    return 0


def _cmd_exploit(args: argparse.Namespace) -> int:
    package = _resolve_package(args)
    target = load_genome(args.target)
    presets = package.load_presets(args.presets, args.max_presets, args.seed)
    if not presets:
        raise ValueError(f"presets {args.presets!r} produced no deals")
    client = _build_client(
        args.provider,
        args.model,
        args.max_tokens,
        reasoning_effort=args.reasoning_effort,
    )
    proposer_client = _build_proposer_client(args, client)
    run_dir = _run_dir(args.runs_dir, args.run_id)
    archive = TraceArchive.for_run(run_dir)
    suite = _build_suite(
        package,
        args,
        client=client,
        embedder=_build_embedder(args.provider, args.embedder_model),
        archive=archive,
    )
    proposer_max_tokens = _resolve_proposer_max_tokens(args.proposer_max_tokens)
    if proposer_max_tokens is None:
        player_max = int(client.max_tokens or 0)
        proposer_max_tokens = max(16384, player_max)
    proposer = MetaHarnessProposer(
        proposer_client,
        archive=archive,
        domain_brief=package.domain_brief,
        schema=suite.schema,
        max_tokens=proposer_max_tokens,
    )
    eval_presets: list[dict[str, Any]] | None = None
    if args.eval_presets:
        eval_presets = package.load_presets(
            args.eval_presets, args.max_eval_presets, args.seed
        )
    report = suite.run_exploitability(
        target,
        presets,
        eval_presets=eval_presets,
        steps=args.steps,
        proposer=proposer,
    )
    best_genome = report.best_response_genome or target
    best_path = run_dir / "best_response.json"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    best_path.write_text(
        json.dumps(best_genome.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    payload = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "command": "exploit",
        "env": args.env,
        "target_genome_id": target.genome_id,
        "genome_hash": canonical_genome_hash(target),
        "split": infer_split_provenance(args.eval_presets or args.presets, args.split),
        "group_spaces": normalize_group_space_mode(args.group_spaces),
        "steps": args.steps,
        **report.as_dict(),
        "run_dir": str(run_dir),
        "best_response_path": str(best_path),
        "usage": _usage_dict(client.total_usage),
    }
    _write_result(run_dir, payload)
    print(_JSON(payload, indent=2, sort_keys=True))
    return 0


def _cmd_ablate(args: argparse.Namespace) -> int:
    package = _resolve_package(args)
    opponent = _resolve_opponent(package, args.opponent)
    champion = load_genome(args.champion)
    baseline = load_genome(args.baseline)
    presets = _presets_for(package, args)
    client = _build_client(
        args.provider,
        args.model,
        args.max_tokens,
        reasoning_effort=args.reasoning_effort,
    )
    suite = _build_suite(
        package,
        args,
        client=client,
        embedder=_build_embedder(args.provider, args.embedder_model),
    )
    report = suite.run_ablation(champion, baseline, presets, opponent_name=opponent)
    payload: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "command": "ablate",
        "env": args.env,
        "genome_id": champion.genome_id,
        "genome_hash": canonical_genome_hash(champion),
        "changed_slots_vs_gen0": _changed_slots_vs_gen0(champion),
        "opponent": opponent,
        "split": infer_split_provenance(args.presets, args.split),
        "presets": len(presets),
        "provider": client.provider,
        "group_spaces": normalize_group_space_mode(args.group_spaces),
        **report,
        "usage": _usage_dict(client.total_usage),
    }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(_JSON(payload, indent=2, sort_keys=True))
    return 0


def _cmd_nash_conv(args: argparse.Namespace) -> int:
    package = _resolve_package(args)
    genome = load_genome(args.genome)
    client = _build_client(
        args.provider,
        args.model,
        args.max_tokens,
        reasoning_effort=args.reasoning_effort,
    )
    suite = _build_suite(
        package,
        args,
        client=client,
        embedder=_build_embedder(args.provider, args.embedder_model),
        frontier_mix_tau=float(args.frontier_mix_tau),
    )
    small_blind = 1
    big_blind = 2
    raise_amount = 2
    allowed_raise_num = 2
    if args.presets:
        variant_presets = package.load_presets(args.presets, 1, args.seed)
        if variant_presets:
            sample = variant_presets[0]
            small_blind = int(sample.get("small_blind", small_blind))
            big_blind = int(sample.get("big_blind", big_blind))
            raise_amount = int(sample.get("raise_amount", raise_amount))
            allowed_raise_num = int(sample.get("allowed_raise_num", allowed_raise_num))
    if args.allowed_raise_num is not None:
        allowed_raise_num = int(args.allowed_raise_num)
    result = suite.run_exact_nash_conv(
        genome,
        small_blind=small_blind,
        big_blind=big_blind,
        raise_amount=raise_amount,
        allowed_raise_num=allowed_raise_num,
    )
    payload: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "command": "nash-conv",
        "genome_id": genome.genome_id,
        "genome_hash": canonical_genome_hash(genome),
        "changed_slots_vs_gen0": _changed_slots_vs_gen0(genome),
        "frontier_mix_tau": float(suite.frontier_mix_tau),
        "provider": client.provider,
        **result,
    }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(_JSON(payload, indent=2, sort_keys=True))
    return 0


def _cmd_build_report(args: argparse.Namespace) -> int:
    res = build_report(
        args.inputs,
        output_md=args.output_md,
        output_json=args.output_json,
        allow_stub_speech=bool(args.allow_stub_speech),
        strict=not bool(args.no_strict),
    )
    print(res["markdown"])
    return 0


def _cmd_inspect_archive(args: argparse.Namespace) -> int:
    run_path = Path(args.run)
    archive_path = run_path / "archive" if (run_path / "archive").is_dir() else run_path
    archive = TraceArchive(archive_path)
    payload = {
        "command": "inspect-archive",
        "archive": str(archive.root),
        "ledger": archive.ledger(),
        "pareto_elites": archive.list_pareto_elites(limit=10),
        "metagame": archive.read_metagame_state(),
    }
    print(_JSON(payload, indent=2, sort_keys=True))
    return 0


# -- Parser -------------------------------------------------------------
def _common(parser: argparse.ArgumentParser, envs: Sequence[str]) -> None:
    parser.add_argument("--env", default="avalon", choices=tuple(envs))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--provider", default="stub")
    parser.add_argument("--model", default=None)
    parser.add_argument("--embedder-model", default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional reasoning effort passed to compatible providers "
        "(e.g. none, low, medium, high)",
    )
    parser.add_argument("--best-of-n", type=int, default=1)
    parser.add_argument(
        "--group-spaces",
        default="all",
        choices=("off", "own", "all"),
        help="Auxiliary subgroup belief spaces: all (default: own + projected adversary), "
        "own, or off",
    )
    parser.add_argument(
        "--disable-claim-updates",
        action="store_true",
        help="Ablation toggle: disable listener RelationalClaimOp belief updates "
        "while preserving pre-draft utterance previews",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of deal workers (1 executes inline with zero thread overhead)",
    )
    parser.add_argument(
        "--actor-concurrency",
        type=int,
        default=None,
        help="Explicit simultaneous-stage actor decide() worker budget per match",
    )
    parser.add_argument(
        "--cost-objective",
        action="store_true",
        help="Include -log(tokens_per_deal) efficiency objective in Pareto optimization",
    )
    parser.add_argument(
        "--frontier-mix-tau",
        type=float,
        default=0.0,
        help="Credal tie-set quantal frontier mixing temperature (0.0 disables mixing)",
    )
    parser.add_argument(
        "--split",
        default=None,
        choices=("train", "select", "sealed_report"),
        help="Optional explicit provenance split tag for schema_version=2 outputs",
    )
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--run-id", default=None)


def _proposer_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--proposer-provider",
        default=None,
        help="LLM provider for MetaHarnessProposer; defaults to --provider",
    )
    parser.add_argument("--proposer-model", default=None)
    parser.add_argument("--proposer-max-tokens", type=int, default=None)
    parser.add_argument("--proposer-base-url", default=None)
    parser.add_argument(
        "--proposer-reasoning-effort",
        default=None,
        help="Optional reasoning effort override for MetaHarnessProposer "
        "(e.g. none, low, medium, high)",
    )


def build_parser() -> argparse.ArgumentParser:
    envs = PluginRegistry().list_names()
    parser = argparse.ArgumentParser(prog="counterarc", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    crossplay = subparsers.add_parser(
        "crossplay", help="topology-aware rotation cross-play against an anchor"
    )
    _common(crossplay, envs)
    crossplay.add_argument("--opponent", default=None)
    crossplay.add_argument(
        "--candidate-policy",
        default=None,
        help="Optional anchor policy override for candidate seats (e.g. a0 for homogeneous A0 self-play)",
    )
    crossplay.add_argument(
        "--rotation-mode",
        default="auto",
        choices=("auto", "coalition_defense", "selfplay"),
        help="Seat rotation design: auto (1-vs-(N-1)), coalition_defense ((N-1)-vs-1), or selfplay (all-N candidate)",
    )
    crossplay.add_argument("--presets", default="train")
    crossplay.add_argument("--max-presets", type=int, default=None)
    crossplay.add_argument("--genome", default="gen0")
    crossplay.add_argument("--output", default=None)
    crossplay.set_defaults(func=_cmd_crossplay)

    evolve = subparsers.add_parser("evolve", help="run reflective harness evolution")
    _common(evolve, envs)
    _proposer_args(evolve)
    evolve.add_argument("--backend", default="local", choices=("local", "gepa"))
    evolve.add_argument("--mode", default="crossplay", choices=("psro", "crossplay"))
    evolve.add_argument("--opponent", default=None)
    evolve.add_argument("--presets", default="train")
    evolve.add_argument("--val-presets", default=None)
    evolve.add_argument("--report-presets", default=None)
    evolve.add_argument("--max-presets", type=int, default=None)
    evolve.add_argument("--max-val-presets", type=int, default=None)
    evolve.add_argument("--max-report-presets", type=int, default=None)
    evolve.add_argument("--genome", default="gen0")
    evolve.add_argument("--generations", type=int, default=1)
    evolve.add_argument("--max-metric-calls", type=int, default=None)
    evolve.add_argument(
        "--children-per-gen",
        type=int,
        default=1,
        help="Number of children evaluated per generation in LocalParetoBackend (1..4)",
    )
    evolve.add_argument(
        "--tune-params",
        action="store_true",
        help="Screen bounded PARAMS with OfflineTraceEvaluator + ParamsTuner in LocalParetoBackend",
    )
    evolve.add_argument(
        "--target-slots",
        default=None,
        help="Optional comma-separated subset of genome slots to evolve",
    )
    evolve.set_defaults(func=_cmd_evolve)

    ablate = subparsers.add_parser(
        "ablate",
        help="leave-one-slot-out, add-one-slot-in, and .py-vs-.md grouped Shapley attribution",
    )
    _common(ablate, envs)
    ablate.add_argument("--champion", required=True)
    ablate.add_argument("--baseline", default="gen0")
    ablate.add_argument("--opponent", default=None)
    ablate.add_argument("--presets", default="report")
    ablate.add_argument("--max-presets", type=int, default=None)
    ablate.add_argument("--output", default=None)
    ablate.set_defaults(func=_cmd_ablate)

    exploit = subparsers.add_parser(
        "exploit", help="bounded best-response unilateral regret"
    )
    _common(exploit, envs)
    _proposer_args(exploit)
    exploit.add_argument("--target", required=True)
    exploit.add_argument("--presets", default="train")
    exploit.add_argument("--max-presets", type=int, default=None)
    exploit.add_argument("--eval-presets", default=None)
    exploit.add_argument("--max-eval-presets", type=int, default=None)
    exploit.add_argument("--steps", type=int, default=2)
    exploit.set_defaults(func=_cmd_exploit)

    nash_conv = subparsers.add_parser(
        "nash-conv",
        help="exact infoset prefix-tree NashConv evaluation (Leduc Hold'em)",
    )
    _common(nash_conv, envs)
    nash_conv.add_argument("--genome", default="gen0")
    nash_conv.add_argument(
        "--presets",
        default=None,
        help="Optional preset/variant name (e.g. deep_raises, holdout) supplying betting rules",
    )
    nash_conv.add_argument(
        "--allowed-raise-num",
        type=int,
        default=None,
        help="Override maximum raises per round (e.g. 2 for standard, 3 for deep_raises)",
    )
    nash_conv.add_argument("--output", default=None)
    nash_conv.set_defaults(func=_cmd_nash_conv)

    report_cmd = subparsers.add_parser(
        "build-report",
        help="validate v2 run JSONs through the 6 report integrity gates and emit Markdown",
    )
    report_cmd.add_argument("inputs", nargs="+")
    report_cmd.add_argument("--output-md", default=None)
    report_cmd.add_argument("--output-json", default=None)
    report_cmd.add_argument("--allow-stub-speech", action="store_true")
    report_cmd.add_argument("--no-strict", action="store_true")
    report_cmd.set_defaults(func=_cmd_build_report)

    inspect = subparsers.add_parser("inspect-archive", help="read a Meta-Harness run archive")
    inspect.add_argument("--run", required=True)
    inspect.set_defaults(func=_cmd_inspect_archive)

    return parser


def _normalise_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.command in {"inspect-archive", "build-report"}:
        return args
    if args.run_id is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        mode = args.mode if args.command == "evolve" else "crossplay"
        args.run_id = f"{args.command}_{mode}_{stamp}"
    return args


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = _normalise_args(parser.parse_args(argv))
    try:
        return int(args.func(args))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"counterarc: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
