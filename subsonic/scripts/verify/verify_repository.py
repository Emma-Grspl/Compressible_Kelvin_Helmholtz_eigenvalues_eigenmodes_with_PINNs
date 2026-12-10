#!/usr/bin/env python3
"""Fast, non-numerical validation of the reorganized scientific repository."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.atlas.paths import validate_atlas  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def check_transfer() -> dict[str, object]:
    source = ROOT / "validation/freeze_manifests/TRANSFER_MANIFEST_V2.json"
    plan = {row["current_path"]: row["destination_path"] for row in csv_rows(
        ROOT / "validation/provenance/migration_20261121/MIGRATION_PLAN.csv"
    )}
    payload = json.loads(source.read_text(encoding="utf-8"))
    failures = []
    for record in payload["files"]:
        old = "incoming_JZ_20261120_V2/" + record["destination"]
        relative = plan.get(old)
        if not relative:
            failures.append({"source": old, "problem": "NOT_IN_MIGRATION_PLAN"})
            continue
        path = ROOT / relative
        if not path.is_file():
            failures.append({"path": relative, "problem": "MISSING"})
        elif path.stat().st_size != record["bytes"]:
            failures.append({"path": relative, "problem": "SIZE_MISMATCH"})
        elif sha256(path) != record["sha256"]:
            failures.append({"path": relative, "problem": "SHA256_MISMATCH"})
    return {"files": len(payload["files"]), "status": "PASS" if not failures else "FAIL", "failures": failures[:50]}


def check_p12_models() -> dict[str, object]:
    manifest = csv_rows(ROOT / "results/uncertainty/jean_zay_final_run/p12_best/P12_BEST_CHECKPOINT_MANIFEST.csv")
    failures = []
    for record in manifest:
        project = record["project"]
        seed = record["seed"]
        if project == "P1":
            relative = f"models/p1_best/seed_{seed}/model_best.pt"
        else:
            relative = f"models/p2_best/{record['variant']}/seed_{seed}/model_best.pt"
        path = ROOT / relative
        if not path.is_file():
            failures.append({"path": relative, "problem": "MISSING"})
        elif sha256(path) != record["checkpoint_sha256"]:
            failures.append({"path": relative, "problem": "SHA256_MISMATCH"})
    return {"models": len(manifest), "status": "PASS" if len(manifest) == 15 and not failures else "FAIL", "failures": failures}


def check_npz() -> dict[str, object]:
    profiles = sorted((ROOT / "data/classical").rglob("*.npz"))
    failures = []
    schema_counts: Counter[tuple[str, ...]] = Counter()
    for path in profiles:
        try:
            with zipfile.ZipFile(path) as archive:
                names = tuple(sorted(name[:-4] for name in archive.namelist() if name.endswith(".npy")))
                schema_counts[names] += 1
        except (OSError, zipfile.BadZipFile) as exc:
            failures.append({"path": path.relative_to(ROOT).as_posix(), "problem": str(exc)})
    train = len(list((ROOT / "data/classical/train/TRAIN_720").glob("*.npz")))
    test = len(list((ROOT / "data/classical/test/SEALED_TEST_2000").glob("*.npz")))
    return {
        "opened_profiles": len(profiles), "train_profiles": train, "test_profiles": test,
        "schema_counts": {"|".join(key): value for key, value in schema_counts.items()},
        "status": "PASS" if train == 720 and test == 2000 and not failures else "FAIL",
        "failures": failures[:50],
        "p3_equivalence": "See validation/scientific/p0_p3_reference_comparison/SUMMARY.json",
    }


def check_p3_sealed_test() -> dict[str, object]:
    base = ROOT / "data/p3/sealed_test2000_v1"
    manifest_path = ROOT / "validation/integrity/p3_sealed_test_20261121/SOURCE_SHA256.tsv"
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        manifest = list(csv.DictReader(handle, delimiter="\t"))
    failures = []
    actual = {path.relative_to(base).as_posix(): path for path in base.rglob("*") if path.is_file()}
    for record in manifest:
        path = actual.get(record["relative_path"])
        if path is None:
            failures.append({"path": record["relative_path"], "problem": "MISSING"})
        elif path.stat().st_size != int(record["size_bytes"]):
            failures.append({"path": record["relative_path"], "problem": "SIZE_MISMATCH"})
        elif sha256(path) != record["sha256"]:
            failures.append({"path": record["relative_path"], "problem": "SHA256_MISMATCH"})
    labels = base / "labels"
    cardinalities = {
        "npz": len(list(labels.glob("*.npz"))),
        "individual_json": len(list(labels.glob("*.json"))),
        "global_metadata": len([path for path in base.iterdir() if path.is_file()]),
        "total_files": len(actual),
        "total_bytes": sum(path.stat().st_size for path in actual.values()),
    }
    expected = {"npz": 2000, "individual_json": 2000, "global_metadata": 5, "total_files": 4005, "total_bytes": 800125878}
    comparison = json.loads((ROOT / "validation/scientific/p0_p3_reference_comparison/SUMMARY.json").read_text())
    checks = {
        "manifest_records": len(manifest) == 4005,
        "listed_equals_actual": set(actual) == {row["relative_path"] for row in manifest},
        "cardinalities": cardinalities == expected,
        "sha256": not failures,
        "p0_p3_comparison": comparison.get("status") == "PASS",
    }
    return {
        "destination": base.relative_to(ROOT).as_posix(), "checks": checks,
        "cardinalities": cardinalities, "sha256_checked": len(manifest) - len(failures),
        "comparison": {
            "mapped_points": comparison.get("mapped_points"),
            "field_comparisons": comparison.get("field_comparisons"),
            "classifications": comparison.get("classification_counts"),
        },
        "status": "PASS" if all(checks.values()) else "FAIL", "failures": failures[:50],
    }


def check_text_formats() -> dict[str, object]:
    failures = []
    counts = Counter()
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        try:
            if path.suffix.lower() == ".json":
                json.loads(path.read_text(encoding="utf-8-sig")); counts["json"] += 1
            elif path.suffix.lower() in {".csv", ".tsv"}:
                delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
                with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
                    next(csv.reader(handle, delimiter=delimiter), None)
                counts[path.suffix.lower()[1:]] += 1
            elif path.suffix.lower() == ".py":
                ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path)); counts["python"] += 1
        except Exception as exc:  # validation must report every malformed frozen artifact
            failures.append({"path": path.relative_to(ROOT).as_posix(), "problem": f"{type(exc).__name__}: {exc}"})
    return {"opened": dict(counts), "status": "PASS" if not failures else "FAIL", "failures": failures[:100]}


def check_scientific_counts() -> dict[str, object]:
    modal = csv_rows(ROOT / "results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv")
    pointwise = csv_rows(ROOT / "results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/P4_POINTWISE_SPECTRAL_ERROR_BOUNDS_42000.csv")
    configurations = csv_rows(ROOT / "results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv")
    totals: defaultdict[str, dict[str, int]] = defaultdict(lambda: {"attempted": 0, "joint_pass": 0})
    for row in configurations:
        totals[row["method"]]["attempted"] += int(row["n_attempted"])
        totals[row["method"]]["joint_pass"] += int(row["final_joint_pass"])
    p3_summary_path = ROOT / (
        "results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/"
        "runs/C50_N720_SPECTRAL_MODAL_FULL_01/final_evaluation/SUMMARY.json"
    )
    p3 = json.loads(p3_summary_path.read_text(encoding="utf-8"))
    rescored = sum(row.get("rescoring_applied", "").lower() == "true" for row in pointwise)
    expected_totals = {
        "PINN_direct_GPU": {"attempted": 18000, "joint_pass": 17878},
        "PINN_seeded_shooting": {"attempted": 18000, "joint_pass": 17978},
        "random_seeded_shooting": {"attempted": 6000, "joint_pass": 5363},
    }
    actual = dict(totals)
    checks = {
        "p12_modal_evaluations": len(modal) == 115,
        "p3_joint_success": p3.get("n_total") == 2000 and p3.get("passes") == 1984,
        "p4_pointwise_evaluations": len(pointwise) == 42000,
        "p4_rescored_points": rescored == 834,
        "p4_configurations": len(configurations) == 21,
        "p4_method_totals": actual == expected_totals,
    }
    return {
        "checks": checks, "p12_modal_evaluations": len(modal),
        "p3": {"attempted": p3.get("n_total"), "joint_pass": p3.get("passes")},
        "p4_pointwise_evaluations": len(pointwise), "p4_rescored_points": rescored,
        "p4_configurations": len(configurations), "p4_method_totals": actual,
        "modal_uncertainty": "NOT_APPLIED_TO_P4: domains and scoring conventions differ",
        "status": "PASS" if all(checks.values()) else "FAIL",
    }


def main() -> None:
    atlas = ROOT / (
        "results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/"
        "runs/C50_N720_SPECTRAL_MODAL_FULL_01/atlas/ATLAS.json"
    )
    report = {
        "scope": "Integrity and structural reproducibility only; no numerical retraining or HPC reproduction",
        "transfer": check_transfer(),
        "p12_models": check_p12_models(),
        "p3_atlas": validate_atlas(atlas),
        "classical_npz": check_npz(),
        "p3_sealed_test": check_p3_sealed_test(),
        "text_formats_and_python_syntax": check_text_formats(),
        "scientific_counts": check_scientific_counts(),
    }
    report["status"] = "PASS" if all(
        value.get("status") == "PASS" for value in report.values() if isinstance(value, dict) and "status" in value
    ) else "FAIL"
    destination = ROOT / "validation/scientific/SCIENTIFIC_VALIDATION.json"
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(report["status"] != "PASS")


if __name__ == "__main__":
    main()
