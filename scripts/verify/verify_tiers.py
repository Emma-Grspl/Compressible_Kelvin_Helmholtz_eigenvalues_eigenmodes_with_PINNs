#!/usr/bin/env python3
"""Plan and execute bounded repository verification tiers.

This utility never fetches Git LFS objects and never runs a scientific solver.
It can list exact selectors, inspect the four-object canary allowlist, and run
the pointer-safe metadata pytest tier. Other tiers remain explicit commands so
their binary scope is visible before execution.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST = (
    "subsonic/atlas/models/p3_atlas/checkpoints/HM2_NEUTRAL2/joint/model_state.pt",
    "subsonic/data/p3/sealed_test2000_v1/labels/T2000_0000.npz",
    "supersonic/atlas/checkpoints/REFERENCE/PINN_09/selected_checkpoint.pt",
    "supersonic/experiments/runtime/WORK/KH_SUP_REF2000_V1/experiments/baseline/campaign/"
    "ref2000_production_v2/results/block_068/target_0667/mode_strict.npz",
)
TIERS = {
    "metadata": {
        "selector": "python -m pytest -m metadata -q",
        "requires": "ordinary Git text and directory entries only",
        "status": "runnable_without_LFS_materialization",
    },
    "canary": {
        "selector": "python scripts/verify/run_cpu_canaries.py --regime all",
        "requires": "the four paths listed by --mode canary --dry-run",
        "status": "bounded_frozen_inference_only",
    },
    "result_tables": {
        "selector": "python -m pytest -m result_tables -q",
        "requires": "selected ordinary-Git result tables",
        "status": "not_run_by_this_wrapper",
    },
    "figure": {
        "selector": "python -m pytest -m figure -q",
        "requires": "materialized active publication figures",
        "status": "not_run_by_this_wrapper",
    },
    "checkpoint_integrity": {
        "selector": "python -m pytest -m checkpoint_integrity -q",
        "requires": "65 subsonic and 17 supersonic canonical checkpoint paths",
        "status": "not_run_by_this_wrapper",
    },
    "archive_integrity": {
        "selector": "python -m pytest -m archive_integrity -q",
        "requires": "complete preserved archive payload",
        "status": "not_run_by_this_wrapper",
    },
    "historical_execution": {
        "selector": "no automatic command",
        "requires": "explicit regime-specific authorization and environment",
        "status": "NOT_RUN",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pointer_metadata(relative: str) -> tuple[str, int]:
    raw = subprocess.check_output(["git", "cat-file", "blob", f"HEAD:{relative}"], cwd=ROOT)
    values = {}
    for line in raw.decode("utf-8", errors="replace").splitlines()[1:]:
        if " " in line:
            key, value = line.split(" ", 1)
            values[key] = value
    return values["oid"].removeprefix("sha256:"), int(values["size"])


def allowlist_rows() -> list[dict[str, object]]:
    rows = []
    for relative in ALLOWLIST:
        path = ROOT / relative
        oid, declared_size = pointer_metadata(relative)
        materialized = path.is_file() and not path.open("rb").read(48).startswith(
            b"version https://git-lfs.github.com/spec/v1"
        )
        rows.append(
            {
                "path": relative,
                "lfs_oid": oid,
                "declared_size_bytes": declared_size,
                "materialized": materialized,
                "present": path.is_file(),
                "actual_size_bytes": path.stat().st_size if path.is_file() else None,
                "actual_sha256": sha256(path) if materialized else None,
            }
        )
    return rows


def print_allowlist() -> int:
    rows = allowlist_rows()
    total = sum(int(row["declared_size_bytes"]) for row in rows)
    payload = {
        "allowlist_count": len(rows),
        "declared_total_bytes": total,
        "declared_total_mib": round(total / 1024**2, 6),
        "rows": rows,
        "fetch_command": "git lfs pull --include=" + ",".join(ALLOWLIST),
        "fetch_performed": False,
    }
    print(json.dumps(payload, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list tiers and exact selectors")
    parser.add_argument("--mode", choices=tuple(TIERS), help="plan or run one tier")
    parser.add_argument("--dry-run", action="store_true", help="print required inputs without running pytest")
    parser.add_argument("--check-inputs", action="store_true", help="fail if the canary allowlist is not materialized")
    args = parser.parse_args()
    if args.list or args.mode is None:
        print(json.dumps(TIERS, indent=2))
        if args.mode is None:
            return 0
    if args.mode == "canary":
        if args.dry_run or args.check_inputs:
            print_allowlist()
            if args.check_inputs:
                return 0 if all(row["materialized"] for row in allowlist_rows()) else 2
            return 0
        command = [sys.executable, str(ROOT / "scripts/verify/run_cpu_canaries.py"), "--regime", "all"]
    elif args.mode == "metadata":
        command = [sys.executable, "-m", "pytest", "-m", "metadata", "-q"]
    else:
        print(json.dumps(TIERS[args.mode], indent=2))
        return 0
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
