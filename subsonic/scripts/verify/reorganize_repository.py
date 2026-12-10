#!/usr/bin/env python3
"""Plan, simulate, apply, and verify the KH publication repository migration.

The migration is deliberately file-preserving: it never overwrites a target,
never edits a scientific payload, and records SHA256 before any move.  Frozen
campaign trees keep their internal relative layout.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TRACKING = ROOT / "validation/provenance/migration_20261121"
PLAN = TRACKING / "MIGRATION_PLAN.csv"
SIMULATION = TRACKING / "SIMULATION_REPORT.json"
OPERATIONS = TRACKING / "OPERATIONS_LOG.csv"
EXCLUDED_PREFIXES = ("validation/provenance/migration_20261121/",)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files_for_plan() -> list[Path]:
    result = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel == ".git" or rel.startswith(".git/"):
            continue
        if any(rel.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
            continue
        result.append(path)
    return sorted(result)


def mapped_path(rel: str) -> str:
    prefix_maps = (
        ("experiments/P0_classical_reference/", "results/p0/classical_reference_snapshot/"),
        ("experiments/P1_fixed_M_alpha/", "results/p1/fixed_M_alpha_snapshot/"),
        ("experiments/P2_fixed_M_alpha_sweep/", "results/p2/fixed_M_alpha_sweep_snapshot/"),
        ("experiments/P3_C50_ALL17_CAMPAIGNS/", "results/p3/c50_all17_campaigns/"),
        ("experiments/P3_PINN_atlas/", "results/p3/atlas_campaign_snapshots/"),
        ("experiments/P4_method_comparison/", "results/p4/method_comparison_snapshot/"),
        ("results/P3_P4_article_metric_tables/", "results/p4/article_metric_tables/"),
        ("data/TRAIN/", "data/p3/training_campaigns/"),
        ("data/TEST/", "data/classical/test/legacy_metadata/"),
        ("data/coordinates/", "data/p3/coordinates/"),
        ("manifests/", "validation/provenance/publication_v1_manifests/"),
        ("RESTORATION_PLAN_V1/", "validation/provenance/restoration_plan_v1/"),
        ("reconstruction/P12_PINN_TRAINER_V1/", "src/pinn/reconstruction/P12_PINN_TRAINER_V1/"),
        ("src/p1_p2_partial_snapshot/", "src/pinn/p1_p2_partial_snapshot/"),
        ("scripts/future_figures/", "scripts/generate_figures/future/"),
    )
    for old, new in prefix_maps:
        if rel.startswith(old):
            return new + rel[len(old):]

    incoming = "incoming_JZ_20261120_V2/"
    if rel.startswith(incoming):
        tail = rel[len(incoming):]
        incoming_maps = (
            ("CLASSICAL_NPZ/TRAIN/classical/TRAIN_720/", "data/classical/train/TRAIN_720/"),
            ("CLASSICAL_NPZ/TEST/classical/SEALED_TEST_2000/", "data/classical/test/SEALED_TEST_2000/"),
            (
                "P12_BEST_MODELS/Part_I/experiments/article_redesign/"
                "P1_single_point_physics_only/runs_20k/",
                "models/p1_best/",
            ),
            (
                "P12_BEST_MODELS/Part_I/experiments/article_redesign/"
                "P2_fixed_mach_alpha_sweep/runs/",
                "models/p2_best/",
            ),
            ("P3_ATLAS_WEIGHTS/", "models/p3_atlas/checkpoints/"),
            ("P3_METADATA/atlas/", "data/p3/atlas_metadata/"),
            ("P3_METADATA/sealed_references/", "data/p3/sealed_test_metadata/"),
            ("HOME_SCRIPTS/", "scripts/reproduce/hpc_originals/"),
            ("SCRATCH_FINAL/", "results/uncertainty/jean_zay_final_run/"),
        )
        for old, new in incoming_maps:
            if tail.startswith(old):
                return new + tail[len(old):]
        return "validation/provenance/unclassified_transfer/" + tail

    exact = {
        "MIGRATION_REPORT.md": "validation/provenance/publication_v1_migration_report.md",
        "scripts/VERIFY_PUBLICATION_REPOSITORY.py":
            "validation/provenance/publication_v1_verifier.py",
    }
    return exact.get(rel, rel)


def category(rel: str, destination: str) -> str:
    target = destination.lower()
    if target.startswith("models/p1"): return "P1_MODEL"
    if target.startswith("models/p2"): return "P2_MODEL"
    if target.startswith("models/p3"): return "P3_ATLAS_MODEL"
    if target.startswith("data/classical/train"): return "P0_CLASSICAL_TRAIN"
    if target.startswith("data/classical/test"): return "P0_CLASSICAL_TEST"
    if target.startswith("results/p0"): return "P0_RESULT"
    if target.startswith("results/p1"): return "P1_RESULT"
    if target.startswith("results/p2"): return "P2_RESULT"
    if target.startswith("results/p3") or target.startswith("data/p3"): return "P3_DATA_RESULT"
    if target.startswith("results/p4") or target.startswith("data/p4"): return "P4_DATA_RESULT"
    if target.startswith("results/uncertainty"): return "UNCERTAINTY"
    if target.startswith("src/") or target.startswith("scripts/"): return "SOURCE_CODE"
    if target.startswith("validation/") or target.startswith("reproducibility/"): return "PROVENANCE"
    if target.startswith("manuscript/") or target.startswith("figures/") or target.startswith("tables/"): return "PUBLICATION"
    return "REPOSITORY_SUPPORT"


def freeze_status(rel: str, destination: str) -> str:
    frozen_prefixes = (
        "incoming_JZ_20261120_V2/", "experiments/", "data/TRAIN/",
        "data/coordinates/", "manifests/", "RESTORATION_PLAN_V1/",
        "results/P3_P4_article_metric_tables/",
    )
    if rel.startswith("incoming_JZ_20261120_V2/"):
        return "FROZEN_TRANSFER_V2"
    if rel.startswith(frozen_prefixes):
        return "FROZEN_HISTORICAL_SNAPSHOT"
    if destination.startswith("validation/provenance/publication_v1"):
        return "FROZEN_HISTORICAL_SNAPSHOT"
    return "MODIFIABLE_WORKING_FILE"


def source_origin(rel: str) -> str:
    if rel.startswith("incoming_JZ_20261120_V2/"):
        return "JEAN_ZAY_TRANSFER_V2_20261120"
    if rel.startswith(("experiments/", "data/", "src/", "manifests/", "results/")):
        return "PUBLICATION_V1_LOCAL_SNAPSHOT"
    return "LOCAL_REPOSITORY"


def dependency_note(rel: str) -> str:
    suffix = Path(rel).suffix.lower()
    if suffix in {".py", ".sh", ".slurm", ".yaml", ".yml", ".json"}:
        return "PATH_REFERENCE_AUDIT_REQUIRED"
    if suffix == ".pt":
        return "CHECKPOINT_REGISTRY_AND_LOADER"
    if suffix == ".npz":
        return "NPZ_SCHEMA_AND_CARDINALITY"
    return "NONE_IDENTIFIED"


FIELDS = (
    "current_path", "destination_path", "size_bytes", "sha256",
    "scientific_category", "source_origin", "freeze_status",
    "dependencies", "action", "justification",
)


def command_plan(_: argparse.Namespace) -> None:
    TRACKING.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in files_for_plan():
        rel = path.relative_to(ROOT).as_posix()
        dest = mapped_path(rel)
        move = rel != dest
        rows.append({
            "current_path": rel,
            "destination_path": dest,
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
            "scientific_category": category(rel, dest),
            "source_origin": source_origin(rel),
            "freeze_status": freeze_status(rel, dest),
            "dependencies": dependency_note(rel),
            "action": "MOVE" if move else "KEEP",
            "justification": (
                "Place in canonical P0-P4 architecture without changing bytes"
                if move else "Already canonical or retained as repository root metadata"
            ),
        })
    with PLAN.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"PLAN_WRITTEN {PLAN.relative_to(ROOT)} {len(rows)} files")


def load_plan() -> list[dict[str, str]]:
    if not PLAN.is_file():
        raise RuntimeError("migration plan missing; run plan first")
    with PLAN.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def simulate_rows(rows: list[dict[str, str]]) -> dict:
    destinations: defaultdict[str, list[str]] = defaultdict(list)
    missing = []
    changed = []
    preexisting = []
    unsafe = []
    for row in rows:
        src = ROOT / row["current_path"]
        dst = ROOT / row["destination_path"]
        destinations[row["destination_path"]].append(row["current_path"])
        if not src.is_file():
            missing.append(row["current_path"])
            continue
        if src.stat().st_size != int(row["size_bytes"]) or sha256(src) != row["sha256"]:
            changed.append(row["current_path"])
        if dst != src and dst.exists():
            preexisting.append(row["destination_path"])
        if dst != ROOT and ROOT not in dst.parents:
            unsafe.append(row["destination_path"])
    collisions = {k: v for k, v in destinations.items() if len(v) > 1}
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "planned_files": len(rows),
        "moves": sum(row["action"] == "MOVE" for row in rows),
        "keeps": sum(row["action"] == "KEEP" for row in rows),
        "missing_sources": missing,
        "source_content_changed_after_plan": changed,
        "destination_collisions": collisions,
        "preexisting_destinations": preexisting,
        "unsafe_destinations": unsafe,
        "status": "PASS" if not (missing or changed or collisions or preexisting or unsafe) else "BLOCKED",
    }


def command_simulate(_: argparse.Namespace) -> None:
    report = simulate_rows(load_plan())
    SIMULATION.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(2)


def command_apply(_: argparse.Namespace) -> None:
    rows = load_plan()
    report = simulate_rows(rows)
    if report["status"] != "PASS":
        raise RuntimeError("simulation no longer passes; refusing to move files")
    operations = []
    for row in rows:
        if row["action"] != "MOVE":
            continue
        src = ROOT / row["current_path"]
        dst = ROOT / row["destination_path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
        operations.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "action": "MOVE",
            "source": row["current_path"],
            "destination": row["destination_path"],
            "sha256_before": row["sha256"],
            "rollback_action": "MOVE destination back to source",
        })
    with OPERATIONS.open("w", newline="", encoding="utf-8") as handle:
        fields = ("timestamp_utc", "action", "source", "destination", "sha256_before", "rollback_action")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(operations)
    print(f"APPLIED {len(operations)} non-overwriting file moves")


def command_verify(_: argparse.Namespace) -> None:
    rows = load_plan()
    failures = []
    modified_working_files = []
    moved = 0
    kept = 0
    categories = Counter()
    for row in rows:
        dst = ROOT / row["destination_path"]
        if not dst.is_file():
            failures.append(("MISSING_DESTINATION", row["destination_path"]))
            continue
        size_matches = dst.stat().st_size == int(row["size_bytes"])
        hash_matches = size_matches and sha256(dst) == row["sha256"]
        if not hash_matches:
            if row["freeze_status"] == "MODIFIABLE_WORKING_FILE":
                modified_working_files.append(row["destination_path"])
            else:
                failures.append(("FROZEN_CONTENT_MISMATCH", row["destination_path"]))
                continue
        if row["action"] == "MOVE":
            moved += 1
            if (ROOT / row["current_path"]).exists():
                failures.append(("SOURCE_STILL_EXISTS", row["current_path"]))
        else:
            kept += 1
        categories[row["scientific_category"]] += 1
    payload = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if not failures else "FAIL",
        "verified_files": moved + kept,
        "moved_files": moved,
        "kept_files": kept,
        "category_counts": dict(sorted(categories.items())),
        "modified_working_files_after_migration": modified_working_files,
        "failures": failures[:100],
    }
    out = ROOT / "validation/integrity/MIGRATION_SHA256_VERIFICATION.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if failures:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "simulate", "apply", "verify"))
    args = parser.parse_args()
    globals()[f"command_{args.command}"](args)


if __name__ == "__main__":
    main()
