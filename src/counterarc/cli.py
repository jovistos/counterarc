"""Thin stdlib ``argparse`` CLI dispatch for CounterArc v2 (<250 LOC)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from counterarc.suite.evolution import (
    EvolutionWorkflow,
    SuiteRuntimeOptions,
    build_client,
    build_proposer_client,
    default_run_id,
    inspect_archive_workflow,
    load_genome,
    resolve_proposer_max_tokens,
    run_ablate_workflow,
    run_crossplay_workflow,
    run_exploit_workflow,
    run_nash_conv_workflow,
)
from counterarc.suite.registry import PluginRegistry
from counterarc.suite.report import build_report


def _dump(payload: Mapping[str, Any]) -> int:
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _opts(a: argparse.Namespace) -> SuiteRuntimeOptions:
    return SuiteRuntimeOptions(
        env=str(a.env),
        seed=int(a.seed),
        provider=str(a.provider),
        model=a.model,
        embedder_model=a.embedder_model,
        max_tokens=a.max_tokens,
        reasoning_effort=a.reasoning_effort,
        best_of_n=int(a.best_of_n),
        group_spaces=str(a.group_spaces),
        disable_claim_updates=bool(a.disable_claim_updates),
        concurrency=int(a.concurrency),
        actor_concurrency=a.actor_concurrency,
        cost_objective=bool(a.cost_objective),
        frontier_mix_tau=float(a.frontier_mix_tau),
        split=a.split,
        runs_dir=str(a.runs_dir),
        run_id=str(a.run_id),
    )


def _cmd_crossplay(a: argparse.Namespace) -> int:
    return _dump(
        run_crossplay_workflow(
            _opts(a), genome_source=a.genome, presets_name=a.presets,
            max_presets=a.max_presets, opponent=a.opponent,
            candidate_policy=a.candidate_policy, rotation_mode=a.rotation_mode,
            output=a.output,
        ).model_dump(mode="json")
    )


def _cmd_evolve(a: argparse.Namespace) -> int:
    return _dump(
        EvolutionWorkflow().run(
            _opts(a), backend_name=a.backend, mode=a.mode, opponent=a.opponent,
            presets_name=a.presets, max_presets=a.max_presets,
            val_presets_name=a.val_presets, max_val_presets=a.max_val_presets,
            report_presets_name=a.report_presets, max_report_presets=a.max_report_presets,
            genome_source=a.genome, generations=a.generations,
            max_metric_calls=a.max_metric_calls, children_per_gen=a.children_per_gen,
            tune_params=bool(a.tune_params), target_slots_raw=a.target_slots,
            proposer_provider=a.proposer_provider, proposer_model=a.proposer_model,
            proposer_max_tokens=a.proposer_max_tokens, proposer_base_url=a.proposer_base_url,
            proposer_reasoning_effort=a.proposer_reasoning_effort,
        ).model_dump(mode="json")
    )


def _cmd_exploit(a: argparse.Namespace) -> int:
    return _dump(
        run_exploit_workflow(
            _opts(a), target_source=a.target, presets_name=a.presets,
            max_presets=a.max_presets, eval_presets_name=a.eval_presets,
            max_eval_presets=a.max_eval_presets, steps=a.steps,
            proposer_provider=a.proposer_provider, proposer_model=a.proposer_model,
            proposer_max_tokens=a.proposer_max_tokens, proposer_base_url=a.proposer_base_url,
            proposer_reasoning_effort=a.proposer_reasoning_effort,
        ).model_dump(mode="json")
    )


def _cmd_ablate(a: argparse.Namespace) -> int:
    return _dump(
        run_ablate_workflow(
            _opts(a), champion_source=a.champion, baseline_source=a.baseline,
            opponent=a.opponent, presets_name=a.presets,
            max_presets=a.max_presets, output=a.output,
        ).model_dump(mode="json")
    )


def _cmd_nash_conv(a: argparse.Namespace) -> int:
    return _dump(
        run_nash_conv_workflow(
            _opts(a), genome_source=a.genome, presets_name=a.presets,
            allowed_raise_num=a.allowed_raise_num, output=a.output,
        ).model_dump(mode="json")
    )


def _cmd_build_report(a: argparse.Namespace) -> int:
    res = build_report(
        a.inputs, output_md=a.output_md, output_json=a.output_json,
        allow_stub_speech=bool(a.allow_stub_speech), strict=not bool(a.no_strict),
    )
    print(res["markdown"])
    return 0


def _add_common(p: argparse.ArgumentParser, envs: Sequence[str]) -> None:
    p.add_argument("--env", default="avalon", choices=tuple(envs))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--provider", default="stub")
    for flag in ("--model", "--embedder-model", "--reasoning-effort", "--run-id"):
        p.add_argument(flag, default=None)
    for flag in ("--max-tokens", "--actor-concurrency"):
        p.add_argument(flag, type=int, default=None)
    p.add_argument("--best-of-n", type=int, default=1)
    p.add_argument("--group-spaces", default="all", choices=("off", "own", "all"))
    p.add_argument("--disable-claim-updates", action="store_true")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--cost-objective", action="store_true")
    p.add_argument("--frontier-mix-tau", type=float, default=0.0)
    p.add_argument("--split", default=None, choices=("train", "select", "sealed_report"))
    p.add_argument("--runs-dir", default="runs")


def _add_proposer(p: argparse.ArgumentParser) -> None:
    for f in ("--proposer-provider", "--proposer-model", "--proposer-base-url", "--proposer-reasoning-effort"):
        p.add_argument(f, default=None)
    p.add_argument("--proposer-max-tokens", type=int, default=None)


def build_parser() -> argparse.ArgumentParser:
    envs = PluginRegistry().list_names()
    parser = argparse.ArgumentParser(prog="counterarc", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cp = sub.add_parser("crossplay", help="topology-aware rotation cross-play")
    _add_common(cp, envs)
    for f in ("--opponent", "--candidate-policy", "--output"):
        cp.add_argument(f, default=None)
    cp.add_argument("--rotation-mode", default="auto", choices=("auto", "coalition_defense", "selfplay"))
    cp.add_argument("--presets", default="train")
    cp.add_argument("--max-presets", type=int, default=None)
    cp.add_argument("--genome", default="gen0")
    cp.set_defaults(func=_cmd_crossplay)

    ev = sub.add_parser("evolve", help="run reflective harness evolution")
    _add_common(ev, envs)
    _add_proposer(ev)
    ev.add_argument("--backend", default="local", choices=("local", "gepa"))
    ev.add_argument("--mode", default="crossplay", choices=("psro", "crossplay"))
    for f in ("--opponent", "--val-presets", "--report-presets", "--target-slots"):
        ev.add_argument(f, default=None)
    for f in ("--max-presets", "--max-val-presets", "--max-report-presets", "--max-metric-calls"):
        ev.add_argument(f, type=int, default=None)
    ev.add_argument("--presets", default="train")
    ev.add_argument("--genome", default="gen0")
    ev.add_argument("--generations", type=int, default=1)
    ev.add_argument("--children-per-gen", type=int, default=1)
    ev.add_argument("--tune-params", action="store_true")
    ev.set_defaults(func=_cmd_evolve)

    ab = sub.add_parser("ablate", help="slot Shapley ablation attribution")
    _add_common(ab, envs)
    ab.add_argument("--champion", required=True)
    ab.add_argument("--baseline", default="gen0")
    ab.add_argument("--presets", default="report")
    ab.add_argument("--max-presets", type=int, default=None)
    for f in ("--opponent", "--output"):
        ab.add_argument(f, default=None)
    ab.set_defaults(func=_cmd_ablate)

    ex = sub.add_parser("exploit", help="bounded best-response unilateral regret")
    _add_common(ex, envs)
    _add_proposer(ex)
    ex.add_argument("--target", required=True)
    ex.add_argument("--presets", default="train")
    ex.add_argument("--eval-presets", default=None)
    for f in ("--max-presets", "--max-eval-presets"):
        ex.add_argument(f, type=int, default=None)
    ex.add_argument("--steps", type=int, default=2)
    ex.set_defaults(func=_cmd_exploit)

    nc = sub.add_parser("nash-conv", help="exact infoset prefix-tree NashConv")
    _add_common(nc, envs)
    nc.add_argument("--genome", default="gen0")
    for f in ("--presets", "--output"):
        nc.add_argument(f, default=None)
    nc.add_argument("--allowed-raise-num", type=int, default=None)
    nc.set_defaults(func=_cmd_nash_conv)

    rep = sub.add_parser("build-report", help="validate v2 JSONs and emit Markdown")
    rep.add_argument("inputs", nargs="+")
    for f in ("--output-md", "--output-json"):
        rep.add_argument(f, default=None)
    rep.add_argument("--allow-stub-speech", action="store_true")
    rep.add_argument("--no-strict", action="store_true")
    rep.set_defaults(func=_cmd_build_report)

    ins = sub.add_parser("inspect-archive", help="read a Meta-Harness run archive")
    ins.add_argument("--run", required=True)
    ins.set_defaults(func=lambda a: _dump(inspect_archive_workflow(a.run)))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command not in {"inspect-archive", "build-report"} and args.run_id is None:
        args.run_id = default_run_id(args.command, args.mode if args.command == "evolve" else None)
    try:
        return int(args.func(args))
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"counterarc: {exc}", file=sys.stderr)
        return 2


__all__ = ["build_client", "build_parser", "build_proposer_client", "load_genome", "main", "resolve_proposer_max_tokens"]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
