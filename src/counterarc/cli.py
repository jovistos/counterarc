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


def _build_proposer_client(args: argparse.Namespace, player_client: LLMClient) -> LLMClient:
    if not any(
        item is not None
        for item in (
            args.proposer_provider,
            args.proposer_model,
            args.proposer_max_tokens,
            args.proposer_base_url,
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
    if text.strip().lower() in {"gen0", "gen-0", "seed"}:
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


def _build_suite(
    package: EnvironmentPackage,
    args: argparse.Namespace,
    *,
    client: LLMClient,
    embedder: Any | None,
    archive: TraceArchive | None = None,
) -> BenchmarkSuite:
    return BenchmarkSuite(
        package,
        client=client,
        embedder=embedder,
        seed=args.seed,
        concurrency=args.concurrency,
        best_of_n=args.best_of_n,
        group_space_mode=normalize_group_space_mode(args.group_spaces),
        archive=archive,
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
        "usage": _usage_dict(suite.last_compute_usage.get("total"))
        or _usage_dict(client.total_usage),
        "client_usage": _usage_dict(client.total_usage),
    }


# -- Commands -----------------------------------------------------------
def _cmd_crossplay(args: argparse.Namespace) -> int:
    registry = PluginRegistry()
    package = registry.get(args.env)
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
    )
    summary = suite.run_crossplay(genome, presets, opponent_name=opponent)
    payload: dict[str, Any] = {
        "command": "crossplay",
        "env": args.env,
        "genome_id": genome.genome_id,
        "opponent": opponent,
        "group_spaces": normalize_group_space_mode(args.group_spaces),
        "presets": len(presets),
        "provider": client.provider,
        "model": client.model,
        "reasoning_effort": client.reasoning_effort,
        **_summary_payload(summary, suite=suite, client=client),
    }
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
        proposer_max_tokens = max(4096, player_max)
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
        backend = LocalParetoBackend(
            proposer, archive=archive, schema=suite.schema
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
        return suite.evaluate_batch(
            candidate,
            scenarios,  # type: ignore[arg-type]
            mode=args.mode,
            opponent_name=opponent,
            record_in_league=not is_holdout,
        )

    result: OptimizationResult = backend.optimize(genome, evaluator, config=config)
    sealed_report: dict[str, Any] | None = None
    if report_presets:
        comparison = suite.compare_genomes(
            result.champion,
            genome,
            report_presets,
            opponent_name=opponent,
        )
        sealed_report = comparison.as_dict()
    champion_path = run_dir / "champion.json"
    champion_path.parent.mkdir(parents=True, exist_ok=True)
    champion_path.write_text(
        json.dumps(result.champion.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    payload = {
        "command": "evolve",
        "env": args.env,
        "backend": args.backend,
        "mode": args.mode,
        "opponent": opponent,
        "group_spaces": normalize_group_space_mode(args.group_spaces),
        "generations": result.generations_completed,
        "pareto_size": len(result.pareto_front),
        "history_size": len(result.history),
        "champion": result.best.as_dict(),
        "archive": str(archive.root),
        "run_dir": str(run_dir),
        "champion_path": str(champion_path),
        "objectives": dict(result.best.objective_scores),
        "target_slots": list(target_slots),
        "sealed_report": sealed_report,
        "proposer": {
            "provider": proposer_client.provider,
            "model": proposer_client.model,
            "target_slots": list(target_slots),
            "usage": _usage_dict(proposer_client.usage_by_stage.get("proposal")),
        },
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
        proposer_max_tokens = max(4096, player_max)
    proposer = MetaHarnessProposer(
        proposer_client,
        archive=archive,
        domain_brief=package.domain_brief,
        schema=suite.schema,
        max_tokens=proposer_max_tokens,
    )
    report = suite.run_exploitability(
        target, presets, steps=args.steps, proposer=proposer
    )
    best_genome = report.best_response_genome or target
    best_path = run_dir / "best_response.json"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    best_path.write_text(
        json.dumps(best_genome.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    payload = {
        "command": "exploit",
        "env": args.env,
        "target_genome_id": target.genome_id,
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
        default="off",
        choices=("off", "own", "all"),
        help="Auxiliary subgroup belief spaces: off (default), own, or all "
        "(own + projected adversary)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of deal workers (1 executes inline with zero thread overhead)",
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


def build_parser() -> argparse.ArgumentParser:
    envs = PluginRegistry().list_names()
    parser = argparse.ArgumentParser(prog="counterarc", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    crossplay = subparsers.add_parser(
        "crossplay", help="topology-aware rotation cross-play against an anchor"
    )
    _common(crossplay, envs)
    crossplay.add_argument("--opponent", default=None)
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
        "--target-slots",
        default=None,
        help="Optional comma-separated subset of genome slots to evolve",
    )
    evolve.set_defaults(func=_cmd_evolve)

    exploit = subparsers.add_parser(
        "exploit", help="bounded best-response unilateral regret"
    )
    _common(exploit, envs)
    _proposer_args(exploit)
    exploit.add_argument("--target", required=True)
    exploit.add_argument("--presets", default="train")
    exploit.add_argument("--max-presets", type=int, default=None)
    exploit.add_argument("--steps", type=int, default=2)
    exploit.set_defaults(func=_cmd_exploit)

    inspect = subparsers.add_parser("inspect-archive", help="read a Meta-Harness run archive")
    inspect.add_argument("--run", required=True)
    inspect.set_defaults(func=_cmd_inspect_archive)

    return parser


def _normalise_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.command == "inspect-archive":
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
