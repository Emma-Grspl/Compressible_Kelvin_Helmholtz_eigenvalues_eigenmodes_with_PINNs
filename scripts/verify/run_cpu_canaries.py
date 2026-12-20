#!/usr/bin/env python3
"""Run one frozen, read-only CPU inference canary per physical regime.

The adapters call the preserved validators directly.  They do not train,
optimize, shoot, reconstruct a classical solution, or write scientific trees.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def subsonic_canary() -> dict[str, Any]:
    path = ROOT / "subsonic/scripts/verify/validate_local_inference.py"
    validator = import_file(path, "article_kh_subsonic_canary")
    validator.P3_CANARIES = ("T2000_0000",)
    rows = validator.p3_canaries()
    if len(rows) != 1 or rows[0]["status"] != "PASS":
        raise RuntimeError(f"Subsonic canary failed: {rows}")
    return {
        "status": "PASS",
        "historical_validator": path.relative_to(ROOT).as_posix(),
        "target": rows[0],
    }


def supersonic_canary() -> dict[str, Any]:
    path = ROOT / (
        "supersonic/provenance/historical_figure_tree/historical/"
        "GENERATION_SCRIPTS/export_f04_neural_fields.py"
    )
    exporter = import_file(path, "article_kh_supersonic_canary")
    sup = ROOT / "supersonic"
    shared = sup / "scripts/pipelines/SHARED_DEPENDENCIES/objects"
    with tempfile.TemporaryDirectory(prefix="article_kh_sup_canary_") as temporary:
        compatibility_root = Path(temporary)
        os.symlink(sup / "atlas/checkpoints", compatibility_root / "01_CHECKPOINTS")
        os.symlink(sup / "scripts/pipelines", compatibility_root / "02_PIPELINES")
        os.symlink(
            sup / "classical/references/REF2000_FIX1",
            compatibility_root / "03_REFERENCES",
        )
        exporter.ROOT = compatibility_root
        exporter.REF_ROOT = compatibility_root / "03_REFERENCES"
        exporter.ARCH = shared / (
            "3ebb0362c92853c0d7bafcb3bab7a7b2c00c4a471d45765a0d289e1f675556f7/"
            "kh_supersonic_global_kappa_q_logamp.py"
        )
        exporter.DIRECT_ARCH = shared / (
            "f98d134c0f81494ddd7ecef06f13cc2047221dbe9157183d60373943f9ad0049/"
            "kh_direct_model_v1.py"
        )
        rows = list(csv.DictReader(
            (sup / "evaluation/results/REFERENCE/POINTWISE_FIX1_2000.csv").open(
                encoding="utf-8-sig", newline=""
            )
        ))
        archived = next(row for row in rows if int(row["target_id"]) == 667)
        global_module, direct_module = exporter.load_architectures()
        _, metadata = exporter.infer_one(
            667, exporter.TARGETS[667], global_module, direct_module, archived
        )
    if not metadata["checks"]["accepted"]:
        raise RuntimeError(f"Supersonic canary failed: {metadata['checks']}")
    return {
        "status": "PASS",
        "historical_validator": path.relative_to(ROOT).as_posix(),
        "target": metadata,
    }


def json_default(value: Any):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=("all", "subsonic", "supersonic"), default="all")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    report: dict[str, Any] = {
        "status": "PASS",
        "scope": "read-only frozen CPU canaries; no training, optimization, shooting, or classical solve",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
        },
    }
    if args.regime in {"all", "subsonic"}:
        report["subsonic"] = subsonic_canary()
    if args.regime in {"all", "supersonic"}:
        report["supersonic"] = supersonic_canary()
    payload = json.dumps(report, indent=2, default=json_default, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
