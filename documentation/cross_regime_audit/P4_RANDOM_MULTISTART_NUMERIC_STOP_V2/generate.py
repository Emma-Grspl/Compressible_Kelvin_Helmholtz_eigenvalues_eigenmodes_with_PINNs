#!/usr/bin/env python3
"""Read-only P4 post-processing: stop at first C1-numerically certified mode."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / (
    "subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/"
    "02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/"
    "RANDOM_SEEDED_SHOOTING_BY_POINT.csv"
)
SEEDS = ("11939", "24471", "39077")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def truth(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if path.exists():
        raise RuntimeError(f"Refusing overwrite: {path}")
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    source_rows = read_csv(SOURCE)
    if len(source_rows) != 6000:
        raise RuntimeError("Expected exactly 6000 archived random attempts")
    by_key = {(row["config"], row["test_id"]): row for row in source_rows}
    test_ids = sorted({row["test_id"] for row in source_rows})
    if len(by_key) != 6000 or len(test_ids) != 2000:
        raise RuntimeError("Malformed seed/test population")

    pointwise: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    for order_tuple in itertools.permutations(SEEDS):
        order = "-".join(order_tuple)
        attempts_total = roots = modal = spectral = joint = 0
        spectral_seconds = objective_calls = 0.0
        baseline_joint = sum(
            truth(by_key[(order_tuple[0], test_id)]["joint_success"])
            for test_id in test_ids
        )

        for test_id in test_ids:
            selected = None
            used: list[dict[str, str]] = []
            for seed in order_tuple:
                attempt = by_key[(seed, test_id)]
                used.append(attempt)
                # Selection is deliberately independent of TEST/reference labels.
                if truth(attempt["root_certified"]) and truth(
                    attempt["modal_numeric_C1_pass"]
                ):
                    selected = attempt
                    break

            n_used = len(used)
            attempts_total += n_used
            spectral_seconds_used = sum(float(row["solve_total_s"]) for row in used)
            objective_calls_used = sum(int(row["objective_calls"]) for row in used)
            spectral_seconds += spectral_seconds_used
            objective_calls += objective_calls_used
            certified = selected is not None
            spectral_pass = certified and truth(selected["spectral_threshold_pass"])
            joint_pass = certified and truth(selected["joint_success"])
            roots += int(certified)
            modal += int(certified)
            spectral += int(spectral_pass)
            joint += int(joint_pass)

            pointwise.append(
                {
                    "order": order,
                    "test_id": test_id,
                    "attempts_used": n_used,
                    "attempted_seeds": ";".join(row["config"] for row in used),
                    "selected_seed": selected["config"] if selected else "",
                    "root_accepted": int(certified),
                    "modal_C1_certified": int(certified),
                    "spectral_threshold_pass_after_selection": int(spectral_pass),
                    "joint_success_after_selection": int(joint_pass),
                    "spectral_seconds_used": spectral_seconds_used,
                    "objective_calls_used": objective_calls_used,
                }
            )

        summaries.append(
            {
                "order": order,
                "n_points": len(test_ids),
                "attempts_used": attempts_total,
                "mean_attempts_per_point": attempts_total / len(test_ids),
                "accepted_roots": roots,
                "modal_C1_certified": modal,
                "modal_C1_certification_rate": modal / len(test_ids),
                "spectral_success_after_selection": spectral,
                "joint_success_after_selection": joint,
                "single_start_joint_for_first_seed": baseline_joint,
                "joint_gain_vs_first_seed": joint - baseline_joint,
                "spectral_seconds_used": spectral_seconds,
                "objective_calls_used": int(objective_calls),
                "modal_seconds_available": 0,
            }
        )

    point_path = OUT / "NUMERIC_STOP_POINTWISE_12000.csv"
    summary_path = OUT / "NUMERIC_STOP_SUMMARY_6_PERMUTATIONS.csv"
    write_csv(point_path, pointwise)
    write_csv(summary_path, summaries)

    manifest_path = OUT / "MANIFEST.json"
    if manifest_path.exists():
        raise RuntimeError(f"Refusing overwrite: {manifest_path}")
    manifest = {
        "schema": "KH_SUB_P4_RANDOM_MULTISTART_NUMERIC_STOP_V2",
        "status": "POSTPROCESSING_COMPLETE",
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": sha256(SOURCE),
        "generator": str(Path(__file__).relative_to(ROOT)),
        "generator_sha256": sha256(Path(__file__)),
        "selection_rule": (
            "first attempt with root_certified AND modal_numeric_C1_pass; "
            "TEST spectral/modal/joint labels excluded from stop decision"
        ),
        "n_source_attempts": 6000,
        "n_points": 2000,
        "n_permutations": 6,
        "permutations_are_not_independent_experiments": True,
        "new_numerical_resolution": False,
        "timing_scope": "solve_total_s spectral phase only; modal duration absent",
        "outputs": {
            point_path.name: sha256(point_path),
            summary_path.name: sha256(summary_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
