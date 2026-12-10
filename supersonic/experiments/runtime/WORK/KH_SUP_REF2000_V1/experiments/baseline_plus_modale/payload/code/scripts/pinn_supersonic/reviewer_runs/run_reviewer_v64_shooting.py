#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


REPO = Path.cwd().resolve()

BASE_BENCHMARK = (
    REPO
    / "scripts/pinn_supersonic/"
      "benchmark_atlas2d_shooting_continuousM.py"
)


def resolve(path: str | Path) -> Path:
    p = Path(path).expanduser()

    if not p.is_absolute():
        p = REPO / p

    return p.resolve()


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(
        "reviewer_shooting_base",
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import {path}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",
        required=True,
    )

    parser.add_argument(
        "--output-root",
        required=True,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    predictions = resolve(
        args.predictions
    )

    output_root = resolve(
        args.output_root
    )

    if not predictions.is_file():
        raise FileNotFoundError(
            predictions
        )

    if not BASE_BENCHMARK.is_file():
        raise FileNotFoundError(
            BASE_BENCHMARK
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    bench = load_module(
        BASE_BENCHMARK
    )

    if not hasattr(bench, "PREDICTIONS"):
        raise RuntimeError(
            "Base benchmark no longer exposes PREDICTIONS."
        )

    if not hasattr(bench, "OUTPUT_ROOT"):
        raise RuntimeError(
            "Base benchmark no longer exposes OUTPUT_ROOT."
        )

    bench.PREDICTIONS = predictions
    bench.OUTPUT_ROOT = output_root

    print("=" * 100)
    print("REVIEWER V64 PINN-SEEDED SHOOTING")
    print("=" * 100)
    print("input :", predictions)
    print("output:", output_root)
    print("resume:", args.resume)

    old_argv = sys.argv[:]

    try:
        sys.argv = [
            str(BASE_BENCHMARK),
        ]

        if args.resume:
            sys.argv.append(
                "--resume"
            )

        bench.main()

    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    main()
