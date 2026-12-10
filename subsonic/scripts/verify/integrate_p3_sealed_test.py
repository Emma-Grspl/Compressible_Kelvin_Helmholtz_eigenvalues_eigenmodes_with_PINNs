#!/usr/bin/env python3
"""Plan, copy, and verify the sealed P3 TEST2000 transfer without overwrites."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INCOMING_ROOT = ROOT / "incoming_P3_SEALED_TEST_20261121"
SOURCE = INCOMING_ROOT / "sealed_test2000_v1"
RECEIVED_MANIFEST = INCOMING_ROOT / "SOURCE_SHA256.tsv"
ARCHIVED_MANIFEST = ROOT / "validation/integrity/p3_sealed_test_20261121/SOURCE_SHA256.tsv"
DESTINATION = ROOT / "data/p3/sealed_test2000_v1"
EVIDENCE = ROOT / "validation/provenance/p3_sealed_test_integration_20261121"
PLAN = EVIDENCE / "INTEGRATION_PLAN.csv"
SIMULATION = EVIDENCE / "SIMULATION.json"
VERIFICATION = ROOT / "validation/integrity/p3_sealed_test_20261121/DESTINATION_SHA256_VERIFICATION.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_rows() -> list[dict[str, str]]:
    manifest = RECEIVED_MANIFEST if RECEIVED_MANIFEST.is_file() else ARCHIVED_MANIFEST
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle, delimiter="\t"))
    required = {"relative_path", "size_bytes", "sha256"}
    if not records or not required.issubset(records[0]):
        raise RuntimeError("Source manifest does not have the expected columns")
    return records


def inventory(base: Path) -> dict[str, object]:
    files = [path for path in base.rglob("*") if path.is_file()]
    suffixes = Counter(path.suffix.lower() for path in files)
    return {
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "suffixes": dict(sorted(suffixes.items())),
    }


def build_plan() -> dict[str, object]:
    records = manifest_rows()
    actual = {
        path.relative_to(SOURCE).as_posix(): path
        for path in SOURCE.rglob("*") if path.is_file()
    }
    listed = {record["relative_path"] for record in records}
    failures: list[dict[str, str]] = []
    plan_rows = []
    source_sha256_checked = 0
    for record in records:
        relative = record["relative_path"]
        source = SOURCE / relative
        destination = DESTINATION / relative
        action = "COPY_NEW"
        if not source.is_file():
            action = "BLOCK_MISSING_SOURCE"
        elif source.stat().st_size != int(record["size_bytes"]):
            action = "BLOCK_SOURCE_SIZE_MISMATCH"
        elif sha256(source) != record["sha256"]:
            action = "BLOCK_SOURCE_SHA256_MISMATCH"
        else:
            source_sha256_checked += 1
            if destination.exists():
                if not destination.is_file():
                    action = "BLOCK_NONFILE_COLLISION"
                elif destination.stat().st_size == int(record["size_bytes"]) and sha256(destination) == record["sha256"]:
                    action = "KEEP_IDENTICAL_EXISTING"
                else:
                    action = "BLOCK_DIFFERENT_COLLISION"
        if action.startswith("BLOCK"):
            failures.append({"relative_path": relative, "problem": action})
        plan_rows.append({
            "source_path": source.relative_to(ROOT).as_posix(),
            "destination_path": destination.relative_to(ROOT).as_posix(),
            "size_bytes": record["size_bytes"],
            "sha256": record["sha256"],
            "action": action,
        })
    for relative in sorted(set(actual) - listed):
        failures.append({"relative_path": relative, "problem": "UNLISTED_SOURCE_FILE"})

    PLAN.parent.mkdir(parents=True, exist_ok=True)
    with PLAN.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=plan_rows[0].keys())
        writer.writeheader()
        writer.writerows(plan_rows)
    report = {
        "mode": "DRY_RUN_NO_DATA_WRITES",
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "destination": DESTINATION.relative_to(ROOT).as_posix(),
        "source_inventory": inventory(SOURCE),
        "manifest_records": len(records),
        "manifest_bytes": sum(int(row["size_bytes"]) for row in records),
        "source_sha256_checked": source_sha256_checked,
        "actions": dict(Counter(row["action"] for row in plan_rows)),
        "failures": failures,
        "safe_to_copy": not failures,
    }
    SIMULATION.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def copy_files() -> dict[str, object]:
    simulation = build_plan()
    if not simulation["safe_to_copy"]:
        raise RuntimeError("Simulation found blocking collisions; nothing was copied")
    records = manifest_rows()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    copied = 0
    kept = 0
    for record in records:
        source = SOURCE / record["relative_path"]
        destination = DESTINATION / record["relative_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            kept += 1
            continue
        # Exclusive creation prevents accidental replacement even if state changed after simulation.
        with source.open("rb") as input_handle, destination.open("xb") as output_handle:
            shutil.copyfileobj(input_handle, output_handle, length=1 << 20)
        shutil.copystat(source, destination)
        copied += 1
    report = verify_destination()
    report["copy_result"] = {"copied": copied, "kept_identical": kept}
    VERIFICATION.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "PASS":
        raise RuntimeError("Destination verification failed; source was retained")
    return report


def verify_destination() -> dict[str, object]:
    records = manifest_rows()
    expected = {row["relative_path"]: row for row in records}
    actual = {
        path.relative_to(DESTINATION).as_posix(): path
        for path in DESTINATION.rglob("*") if path.is_file()
    } if DESTINATION.is_dir() else {}
    failures: list[dict[str, str]] = []
    checked_bytes = 0
    for relative, record in expected.items():
        path = actual.get(relative)
        if path is None:
            failures.append({"relative_path": relative, "problem": "MISSING"})
            continue
        expected_size = int(record["size_bytes"])
        if path.stat().st_size != expected_size:
            failures.append({"relative_path": relative, "problem": "SIZE_MISMATCH"})
            continue
        checked_bytes += expected_size
        if sha256(path) != record["sha256"]:
            failures.append({"relative_path": relative, "problem": "SHA256_MISMATCH"})
    for relative in sorted(set(actual) - set(expected)):
        failures.append({"relative_path": relative, "problem": "UNLISTED_DESTINATION_FILE"})
    inv = inventory(DESTINATION) if DESTINATION.is_dir() else {"files": 0, "bytes": 0, "suffixes": {}}
    cardinalities = {
        "npz": inv["suffixes"].get(".npz", 0),
        "individual_json": len(list((DESTINATION / "labels").glob("*.json"))) if DESTINATION.is_dir() else 0,
        "global_metadata": len([p for p in DESTINATION.iterdir() if p.is_file()]) if DESTINATION.is_dir() else 0,
        "total_files": inv["files"],
        "total_bytes": inv["bytes"],
    }
    cardinality_pass = cardinalities == {
        "npz": 2000,
        "individual_json": 2000,
        "global_metadata": 5,
        "total_files": 4005,
        "total_bytes": 800125878,
    }
    report = {
        "source_manifest": (
            RECEIVED_MANIFEST if RECEIVED_MANIFEST.is_file() else ARCHIVED_MANIFEST
        ).relative_to(ROOT).as_posix(),
        "destination": DESTINATION.relative_to(ROOT).as_posix(),
        "manifest_records": len(records),
        "sha256_checked": len(expected) - sum(1 for f in failures if f["problem"] in {"MISSING", "SIZE_MISMATCH"}),
        "bytes_checked": checked_bytes,
        "cardinalities": cardinalities,
        "cardinalities_status": "PASS" if cardinality_pass else "FAIL",
        "failures": failures[:100],
        "status": "PASS" if not failures and cardinality_pass else "FAIL",
    }
    VERIFICATION.parent.mkdir(parents=True, exist_ok=True)
    VERIFICATION.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("simulate", "copy", "verify"))
    args = parser.parse_args()
    if args.command == "simulate":
        report = build_plan()
    elif args.command == "copy":
        report = copy_files()
    else:
        report = verify_destination()
    print(json.dumps(report, indent=2))
    raise SystemExit(report.get("status") == "FAIL" or report.get("safe_to_copy") is False)


if __name__ == "__main__":
    main()
