"""Command-line entrypoints for CounterArc."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from counterarc.archive.proposer import MetaHarnessProposer
from counterarc.archive.store import TraceArchive
from counterarc.core.llm_client import LLMClient, build_embedder
from counterarc.optimizers.local_pareto import LocalParetoBackend
from counterarc.optimizers.protocol import OptimizationConfig, OptimizationResult
from counterarc.plugins.avalon.experiment import AvalonBenchmark
from counterarc.plugins.avalon.presets import (
    SPLIT_NAMES,
    VARIANT_NAMES,
    generate_presets,
    load_crossplay_15_presets,
    load_preset_file,
    split_deck,
)
from counterarc.plugins.decrypto.experiment import DecryptoBenchmark
from counterarc.plugins.decrypto.presets import (
    SPLIT_NAMES as DECRYPTO_SPLIT_NAMES,
)
from counterarc.plugins.decrypto.presets import (
    VARIANT_NAMES as DECRYPTO_VARIANT_NAMES,
)
from counterarc.plugins.decrypto.presets import (
    generate_presets as generate_decrypto_presets,
)
from counterarc.plugins.decrypto.presets import (
    load_preset_file as load_decrypto_preset_file,
)
from counterarc.plugins.decrypto.presets import (
    split_deck as decrypto_split_deck,
)
from counterarc.plugins.leduc.experiment import LeducBenchmark
from counterarc.plugins.leduc.presets import (
    SPLIT_NAMES as LEDUC_SPLIT_NAMES,
)
from counterarc.plugins.leduc.presets import (
    VARIANT_NAMES as LEDUC_VARIANT_NAMES,
)
from counterarc.plugins.leduc.presets import (
    generate_presets as generate_leduc_presets,
)
from counterarc.plugins.leduc.presets import (
    load_preset_file as load_leduc_preset_file,
)
from counterarc.plugins.leduc.presets import (
    split_deck as leduc_split_deck,
)
from counterarc.plugins.welfare_diplomacy.experiment import WelfareDiplomacyBenchmark
from counterarc.plugins.welfare_diplomacy.presets import (
    SPLIT_NAMES as WDIP_SPLIT_NAMES,
)
from counterarc.plugins.welfare_diplomacy.presets import (
    VARIANT_NAMES as WDIP_VARIANT_NAMES,
)
from counterarc.plugins.welfare_diplomacy.presets import (
    generate_presets as generate_wdip_presets,
)
from counterarc.plugins.welfare_diplomacy.presets import (
    load_preset_file as load_wdip_preset_file,
)
from counterarc.plugins.welfare_diplomacy.presets import (
    split_deck as wdip_split_deck,
)
from counterarc.runtime.belief_tracker import VALID_GROUP_SPACE_MODES, normalize_group_space_mode
from counterarc.runtime.genome import GEN0_GENOME, GENOME_SLOT_NAMES, HarnessGenome

_JSON = json.dumps


def _usage_dict(usage: Any | None) -> dict[str, Any] | None:
    if usage is None:
        return None
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0)),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0)),
        "total_tokens": int(getattr(usage, "total_tokens", 0)),
        "api_calls": int(getattr(usage, "api_calls", 0)),
        "latency_ms": float(getattr(usage, "latency_ms", 0.0)),
    }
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
    prop_provider = getattr(args, "proposer_provider", None)
    prop_model = getattr(args, "proposer_model", None)
    prop_max_tokens = getattr(args, "proposer_max_tokens", None)
    prop_base_url = getattr(args, "proposer_base_url", None)
    if not any(item is not None for item in (prop_provider, prop_model, prop_max_tokens, prop_base_url)):
        return player_client
    effective_provider = prop_provider or args.provider
    effective_model = prop_model if prop_provider else (prop_model or args.model)
    effective_max_tokens = _resolve_proposer_max_tokens(prop_max_tokens)
    return _build_client(
        effective_provider,
        effective_model,
        effective_max_tokens,
        base_url=prop_base_url,
        timeout=240.0,
    )


def _parse_target_slots(raw: str | None) -> tuple[str, ...]:
    if not raw or not str(raw).strip():
        return GENOME_SLOT_NAMES
    items = tuple(part.strip() for part in str(raw).split(",") if part.strip())
    if not items:
        return GENOME_SLOT_NAMES
    unknown = [slot for slot in items if slot not in GENOME_SLOT_NAMES]
    if unknown:
        raise ValueError(
            f"unknown target slot(s) {unknown}; expected subset of {list(GENOME_SLOT_NAMES)}"
        )
    return tuple(dict.fromkeys(items))


def _build_embedder(provider: str, embedder_model: str | None) -> Any | None:
    return build_embedder(
        embedder_model,
        default_provider="lmstudio" if provider.strip().lower() in {"lmstudio", "lm-studio"} else "openai",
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
    ledger = path.parent.parent / "ledger.jsonl" if path.name.startswith("gen_") else None
    if ledger is not None and ledger.is_file():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and str(row.get("candidate_id")) == path.name:
                return row
    return {}


def load_presets(
    deck: str,
    *,
    env: str = "avalon",
    max_presets: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Loads a named split/variant, the upstream crossplay deck, or a JSON file."""
    key = str(deck).strip()
    lowered = key.lower()
    env_name = str(env).strip().lower()
    if env_name == "decrypto":
        if lowered in DECRYPTO_SPLIT_NAMES:
            presets = decrypto_split_deck(lowered, seed=seed)
        elif key in DECRYPTO_VARIANT_NAMES:
            presets = generate_decrypto_presets(
                max_presets or 2,
                variant=key,
                seed=seed,
            )
        else:
            presets = load_decrypto_preset_file(key)
    elif env_name == "leduc":
        if lowered in LEDUC_SPLIT_NAMES:
            presets = leduc_split_deck(lowered, seed=seed)
        elif key in LEDUC_VARIANT_NAMES:
            presets = generate_leduc_presets(
                max_presets or 2,
                variant=key,
                seed=seed,
            )
        else:
            presets = load_leduc_preset_file(key)
    elif env_name == "welfare_diplomacy":
        if lowered in WDIP_SPLIT_NAMES:
            presets = wdip_split_deck(lowered, seed=seed)
        elif lowered in WDIP_VARIANT_NAMES:
            presets = generate_wdip_presets(
                max_presets or 2,
                variant=lowered,
                seed=seed,
            )
        else:
            presets = load_wdip_preset_file(key)
    else:
        if lowered in SPLIT_NAMES:
            presets = split_deck(lowered, seed=seed)
        elif lowered in {"crossplay15", "crossplay_15", "upstream_crossplay_15"}:
            presets = load_crossplay_15_presets()
        elif key in VARIANT_NAMES:
            presets = generate_presets(
                max_presets or 2,
                scenario="self_play",
                variant=key,
                seed=seed,
            )
        else:
            presets = load_preset_file(key)
    if max_presets is not None:
        presets = presets[: max(0, int(max_presets))]
    if not presets:
        raise ValueError(f"deck {deck!r} produced no presets")
    return presets


def _run_dir(base: str | Path, run_id: str) -> Path:
    return Path(base) / str(run_id)


def _write_result(run_dir: Path, payload: Mapping[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / "result.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return target


def _build_benchmark(
    env: str,
    *,
    mode: str,
    opponent: str,
    client: LLMClient,
    embedder: Any | None,
    seed: int,
    best_of_n: int,
    group_space_mode: str = "off",
    archive: TraceArchive | None = None,
) -> AvalonBenchmark | DecryptoBenchmark | LeducBenchmark | WelfareDiplomacyBenchmark:
    env_name = str(env).strip().lower()
    clean_group_mode = normalize_group_space_mode(group_space_mode)
    if env_name == "decrypto":
        return DecryptoBenchmark(
            mode=mode,
            opponent=opponent,
            client=client,
            embedder=embedder,
            seed=seed,
            best_of_n=best_of_n,
            group_space_mode=clean_group_mode,
            archive=archive,
        )
    if env_name == "leduc":
        return LeducBenchmark(
            mode=mode,
            opponent=opponent,
            client=client,
            embedder=embedder,
            seed=seed,
            best_of_n=best_of_n,
            group_space_mode=clean_group_mode,
            archive=archive,
        )
    if env_name == "welfare_diplomacy":
        return WelfareDiplomacyBenchmark(
            mode=mode,
            opponent=opponent,
            client=client,
            embedder=embedder,
            seed=seed,
            best_of_n=best_of_n,
            group_space_mode=clean_group_mode,
            archive=archive,
        )
    if env_name == "avalon":
        return AvalonBenchmark(
            mode=mode,
            opponent=opponent,
            client=client,
            embedder=embedder,
            seed=seed,
            best_of_n=best_of_n,
            group_space_mode=clean_group_mode,
            archive=archive,
        )
    raise ValueError(
        f"unsupported env {env!r}; expected 'avalon', 'decrypto', 'leduc', or 'welfare_diplomacy'"
    )


# -- Commands -----------------------------------------------------------
def _cmd_crossplay(args: argparse.Namespace) -> int:
    genome = load_genome(args.genome)
    presets = load_presets(
        args.presets, env=args.env, max_presets=args.max_presets, seed=args.seed
    )
    client = _build_client(
        args.provider,
        args.model,
        getattr(args, "max_tokens", None),
        reasoning_effort=getattr(args, "reasoning_effort", None),
    )
    embedder = _build_embedder(args.provider, getattr(args, "embedder_model", None))
    group_mode = normalize_group_space_mode(getattr(args, "group_spaces", "off"))
    benchmark = _build_benchmark(
        args.env,
        mode="crossplay",
        opponent=args.opponent,
        client=client,
        embedder=embedder,
        seed=args.seed,
        best_of_n=args.best_of_n,
        group_space_mode=group_mode,
    )
    result = benchmark.run_duplicate(genome, presets)
    payload = {
        "command": "crossplay",
        "env": args.env,
        "genome_id": genome.genome_id,
        "opponent": args.opponent,
        "group_spaces": group_mode,
        "presets": len(presets),
        "provider": client.provider,
        "model": client.model,
        "reasoning_effort": client.reasoning_effort,
        "usage": _usage_dict(client.total_usage),
        "candidate": result.candidate.as_dict(),
        "candidate_good": result.candidate_good.as_dict(),
        "candidate_evil": result.candidate_evil.as_dict(),
        "opponent_metrics": result.opponent.as_dict(),
        "mcnemar_p": result.mcnemar_p,
        "anti_cipher_passed": result.anti_cipher_passed,
        "anti_cipher_violations": list(result.anti_cipher_violations),
    }
    if result.candidate_by_side:
        payload["candidate_by_side"] = {
            side: agg.as_dict() for side, agg in result.candidate_by_side.items()
        }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(_JSON(payload, indent=2, sort_keys=True))
    return 0


def _benchmark_for_mode(
    args: argparse.Namespace,
    client: LLMClient,
    *,
    archive: TraceArchive | None = None,
) -> AvalonBenchmark | DecryptoBenchmark | LeducBenchmark | WelfareDiplomacyBenchmark:
    return _build_benchmark(
        args.env,
        mode=args.mode,
        opponent=args.opponent,
        client=client,
        embedder=_build_embedder(args.provider, getattr(args, "embedder_model", None)),
        seed=args.seed,
        best_of_n=args.best_of_n,
        group_space_mode=getattr(args, "group_spaces", "off"),
        archive=archive,
    )


def _cmd_evolve(args: argparse.Namespace) -> int:
    genome = load_genome(args.genome)
    presets = load_presets(
        args.presets, env=args.env, max_presets=args.max_presets, seed=args.seed
    )
    val_presets: list[dict[str, Any]] = []
    if getattr(args, "val_presets", None):
        val_presets = load_presets(
            args.val_presets, env=args.env, max_presets=args.max_presets, seed=args.seed
        )
    client = _build_client(
        args.provider,
        args.model,
        getattr(args, "max_tokens", None),
        reasoning_effort=getattr(args, "reasoning_effort", None),
    )
    proposer_client = _build_proposer_client(args, client)
    proposer_max_tokens = _resolve_proposer_max_tokens(getattr(args, "proposer_max_tokens", None))
    target_slots = _parse_target_slots(getattr(args, "target_slots", None))
    run_dir = _run_dir(args.runs_dir, args.run_id)
    archive = TraceArchive.for_run(run_dir)
    benchmark = _benchmark_for_mode(args, client, archive=archive)
    proposer = MetaHarnessProposer(
        proposer_client,
        archive=archive,
        domain_brief=benchmark.domain_brief(),
        max_tokens=proposer_max_tokens,
    )
    backend: Any
    if args.backend == "gepa":
        from counterarc.optimizers.gepa_backend import GepaEvolutionBackend

        backend = GepaEvolutionBackend(proposer, archive=archive)
    else:
        backend = LocalParetoBackend(proposer, archive=archive)
    config = OptimizationConfig(
        generations=args.generations,
        scenarios=tuple(presets),
        val_scenarios=tuple(val_presets),
        target_slots=target_slots,
        seed=args.seed,
        archive_root=str(archive.root),
        run_id=args.run_id,
        max_metric_calls=args.max_metric_calls,
    )

    def evaluator(candidate: HarnessGenome, scenarios: Sequence[Any]) -> Any:
        return benchmark.evaluate(candidate, scenarios)  # type: ignore[arg-type]

    try:
        result: OptimizationResult = backend.optimize(genome, evaluator, config=config)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    champion_path = run_dir / "champion.json"
    champion_path.write_text(
        json.dumps(result.champion.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    payload = {
        "command": "evolve",
        "env": args.env,
        "backend": args.backend,
        "mode": args.mode,
        "opponent": args.opponent,
        "group_spaces": normalize_group_space_mode(getattr(args, "group_spaces", "off")),
        "generations": result.generations_completed,
        "pareto_size": len(result.pareto_front),
        "history_size": len(result.history),
        "champion": result.best.as_dict(),
        "archive": str(archive.root),
        "run_dir": str(run_dir),
        "champion_path": str(champion_path),
        "objectives": dict(result.best.objective_scores),
        "proposer": {
            "provider": proposer_client.provider,
            "model": proposer_client.model,
            "target_slots": list(target_slots),
            "usage": _usage_dict(proposer_client.usage_by_stage.get("proposal")),
        },
    }
    _write_result(run_dir, payload)
    print(_JSON(payload, indent=2, sort_keys=True))
    return 0


def _cmd_exploit(args: argparse.Namespace) -> int:
    from counterarc.league.exploiter import ExploitabilityEvaluator

    target = load_genome(args.target)
    presets = load_presets(
        args.presets, env=args.env, max_presets=args.max_presets, seed=args.seed
    )
    client = _build_client(
        args.provider,
        args.model,
        getattr(args, "max_tokens", None),
        reasoning_effort=getattr(args, "reasoning_effort", None),
    )
    proposer_client = _build_proposer_client(args, client)
    proposer_max_tokens = _resolve_proposer_max_tokens(getattr(args, "proposer_max_tokens", None))
    group_mode = normalize_group_space_mode(getattr(args, "group_spaces", "off"))
    benchmark = _build_benchmark(
        args.env,
        mode="crossplay",
        opponent="counterarc",
        client=client,
        embedder=_build_embedder(args.provider, getattr(args, "embedder_model", None)),
        seed=args.seed,
        best_of_n=args.best_of_n,
        group_space_mode=group_mode,
    )
    run_dir = _run_dir(args.runs_dir, args.run_id)
    archive = TraceArchive.for_run(run_dir)
    proposer = MetaHarnessProposer(
        proposer_client,
        archive=archive,
        domain_brief=benchmark.domain_brief(),
        max_tokens=proposer_max_tokens,
    )

    def evaluator(genome: HarnessGenome) -> dict[str, float]:
        result = benchmark.run_duplicate(
            genome,
            presets,
            opponent_kind="counterarc",
            opponent_genome=target,
        )
        exploit_fn = getattr(benchmark, "exploit_scores", None)
        if callable(exploit_fn):
            return dict(exploit_fn(result))
        return {
            "candidate_good_win_rate": result.candidate_good.win_rate,
            "candidate_evil_win_rate": result.candidate_evil.win_rate,
        }

    exploder = ExploitabilityEvaluator(
        target,
        evaluator,
        proposer=proposer,
        seed=args.seed,
    )
    report = exploder.run(steps=args.steps)
    payload = {
        "command": "exploit",
        "env": args.env,
        "target_genome_id": target.genome_id,
        "group_spaces": group_mode,
        "steps": report.steps,
        "approx_nash_conv": report.approx_nash_conv,
        "best_score": {
            "candidate_good_win_rate": report.best_score.candidate_good_win_rate,
            "candidate_evil_win_rate": report.best_score.candidate_evil_win_rate,
            "candidate_win_rate": report.best_score.candidate_win_rate,
        },
        "best_candidate": report.best_candidate.to_dict(),
        "run_dir": str(run_dir),
    }
    champion_path = run_dir / "best_response.json"
    champion_path.write_text(
        json.dumps(report.best_candidate.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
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
        "psro": archive.read_psro_payoff_matrix(),
    }
    print(_JSON(payload, indent=2, sort_keys=True))
    return 0


# -- Parser -------------------------------------------------------------
def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--env",
        default="avalon",
        choices=("avalon", "decrypto", "leduc", "welfare_diplomacy"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--provider", default="stub")
    parser.add_argument("--model", default=None)
    parser.add_argument("--embedder-model", default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional reasoning effort passed to compatible providers (e.g. none, low, medium, high)",
    )
    parser.add_argument("--best-of-n", type=int, default=1)
    parser.add_argument(
        "--group-spaces",
        default="off",
        choices=VALID_GROUP_SPACE_MODES,
        help="Auxiliary subgroup belief spaces: off (default), own, or all (own + projected adversary)",
    )
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--run-id", default=None)


def _proposer_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--proposer-provider",
        default=None,
        help="LLM provider for MetaHarnessProposer (deepseek, gemini, openai, lmstudio, stub); defaults to --provider",
    )
    parser.add_argument(
        "--proposer-model",
        default=None,
        help="Model name for MetaHarnessProposer (e.g. deepseek-reasoner, deepseek-chat, gemini-2.5-pro)",
    )
    parser.add_argument(
        "--proposer-max-tokens",
        type=int,
        default=None,
        help="Max completion tokens for proposer rewrites (omit or <=0 for unlimited)",
    )
    parser.add_argument(
        "--proposer-base-url",
        default=None,
        help="Optional custom OpenAI-compatible base URL for MetaHarnessProposer",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="counterarc", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    crossplay = subparsers.add_parser("crossplay", help="paired cross-play against an anchor")
    _common(crossplay)
    crossplay.add_argument(
        "--opponent",
        default="naive",
        choices=(
            "A0",
            "naive",
            "a0",
            "cfr",
            "CFR",
            "rlcard_v1",
            "smart_disband",
            "exploiter",
            "instant_disband",
            "mixed",
        ),
    )
    crossplay.add_argument("--presets", default="train")
    crossplay.add_argument("--max-presets", type=int, default=None)
    crossplay.add_argument("--genome", default="gen0")
    crossplay.add_argument("--output", default=None)
    crossplay.set_defaults(func=_cmd_crossplay)

    evolve = subparsers.add_parser("evolve", help="run reflective harness evolution")
    _common(evolve)
    _proposer_args(evolve)
    evolve.add_argument("--backend", default="local", choices=("local", "gepa"))
    evolve.add_argument("--mode", default="crossplay", choices=("psro", "crossplay"))
    evolve.add_argument(
        "--opponent",
        default="naive",
        choices=(
            "A0",
            "naive",
            "a0",
            "cfr",
            "CFR",
            "rlcard_v1",
            "smart_disband",
            "exploiter",
            "instant_disband",
            "mixed",
        ),
    )
    evolve.add_argument("--presets", default="train")
    evolve.add_argument("--val-presets", default=None)
    evolve.add_argument("--max-presets", type=int, default=None)
    evolve.add_argument("--genome", default="gen0")
    evolve.add_argument("--generations", type=int, default=1)
    evolve.add_argument("--max-metric-calls", type=int, default=None)
    evolve.add_argument(
        "--target-slots",
        default=None,
        help="Optional comma-separated subset of genome slots to evolve",
    )
    evolve.set_defaults(func=_cmd_evolve)

    exploit = subparsers.add_parser("exploit", help="bounded best-response exploitability")
    _common(exploit)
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
    if getattr(args, "run_id", None) is None and hasattr(args, "run_id"):
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        args.run_id = f"{args.command}_{getattr(args, 'mode', 'crossplay')}_{stamp}"
    if hasattr(args, "opponent"):
        args.opponent = "A0" if str(args.opponent).lower() == "a0" else str(args.opponent).lower()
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
