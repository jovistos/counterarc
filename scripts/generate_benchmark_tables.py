#!/usr/bin/env python3
"""CLI wrapper around ``counterarc.suite.report.build_report``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from counterarc.suite.report import build_report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", nargs="+", help="JSON files or directories of v2 run outputs"
    )
    parser.add_argument("--output-md", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--allow-stub-speech", action="store_true")
    parser.add_argument("--no-strict", action="store_true")
    args = parser.parse_args(argv)
    try:
        res = build_report(
            args.inputs,
            output_md=args.output_md,
            output_json=args.output_json,
            allow_stub_speech=args.allow_stub_speech,
            strict=not args.no_strict,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"generate_benchmark_tables: {exc}", file=sys.stderr)
        return 2
    print(res["markdown"])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
