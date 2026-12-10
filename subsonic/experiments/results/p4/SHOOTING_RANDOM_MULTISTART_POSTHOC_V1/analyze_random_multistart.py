#!/usr/bin/env python3
"""Retrospective multi-start analysis of the frozen subsonic random shooting runs.

This script never runs the shooting solver.  It reads the 60 frozen chunk CSVs
(three seeds x twenty chunks), applies the frozen modal-rescoring records only
after selecting an attempt, and writes derived audit tables in this directory.

Selection is deliberately reference-blind: for every TEST2000 point and ordered
seed list, the selected row is the first row whose archived numerical_success
flag is true.  The classical reference and scientific metrics are inspected only
after that selection has been made.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SEEDS = (1234, 2345, 3456)
EXPECTED_IDS = tuple(f"T2000_{i:04d}" for i in range(2000))
RAW_REL = Path(
    "results/p4/method_comparison_snapshot/"
    "C50_FINAL_PINN_VS_SHOOTING_V1_20261109/"
    "RANDOM_SHOOT_TEST2000_V1_20261111"
)
RESCORE_REL = Path(
    "results/p4/method_comparison_snapshot/"
    "C50_FINAL_PINN_VS_SHOOTING_V1_20261109/"
    "MODAL_COVERAGE_RESCORING_V3_20261113"
)
AUDIT_REL = Path(
    "results/p4/method_comparison_snapshot/"
    "C50_FINAL_PINN_VS_SHOOTING_V1_20261109/"
    "RANDOM_SHOOT_TEST2000_AUDIT_V1_20261111/AUDIT.json"
)
FINAL_STATUS_REL = Path(
    "results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/"
    "P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1"}


def as_float(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def quantile(values: Iterable[float | None], probability: float) -> float | None:
    finite = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not finite:
        return None
    if len(finite) == 1:
        return finite[0]
    position = (len(finite) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return finite[lower]
    weight = position - lower
    return finite[lower] * (1.0 - weight) + finite[upper] * weight


def distribution(values: Iterable[float | None], prefix: str) -> dict[str, Any]:
    finite = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return {
        f"{prefix}_n": len(finite),
        f"{prefix}_median": quantile(finite, 0.5),
        f"{prefix}_p95": quantile(finite, 0.95),
        f"{prefix}_max": max(finite) if finite else None,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write an empty CSV: {path}")
    fields = fieldnames or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def load_raw(repo: Path) -> tuple[dict[int, dict[str, dict[str, str]]], list[dict[str, Any]]]:
    raw_dir = repo / RAW_REL
    by_seed: dict[int, dict[str, dict[str, str]]] = {}
    seed_audit: list[dict[str, Any]] = []
    canonical_coords: list[tuple[str, str, str, str]] | None = None
    canonical_labels: list[tuple[str, str]] | None = None

    for seed in SEEDS:
        files = sorted(raw_dir.glob(f"random_seed{seed}_chunk*.csv"))
        if len(files) != 20:
            raise RuntimeError(f"Seed {seed}: expected 20 chunks, found {len(files)}")
        rows: list[dict[str, str]] = []
        for path in files:
            chunk = read_csv(path)
            if len(chunk) != 100:
                raise RuntimeError(f"{path}: expected 100 rows, found {len(chunk)}")
            for row in chunk:
                row["__source_file"] = str(path.relative_to(repo))
            rows.extend(chunk)
        rows.sort(key=lambda row: int(row["test_index"]))
        ids = tuple(row["test_id"] for row in rows)
        if ids != EXPECTED_IDS:
            raise RuntimeError(f"Seed {seed}: TEST2000 IDs/order mismatch")
        if len({row["test_id"] for row in rows}) != 2000:
            raise RuntimeError(f"Seed {seed}: duplicate TEST IDs")
        if any(int(row["seed"]) != seed for row in rows):
            raise RuntimeError(f"Seed {seed}: row seed mismatch")
        coords = [(r["test_id"], r["Mach"], r["eta"], r["alpha"]) for r in rows]
        labels = [(r["test_id"], r["ci_ref"]) for r in rows]
        if canonical_coords is None:
            canonical_coords = coords
            canonical_labels = labels
        elif coords != canonical_coords:
            raise RuntimeError(f"Seed {seed}: coordinates differ from seed {SEEDS[0]}")
        elif labels != canonical_labels:
            raise RuntimeError(f"Seed {seed}: frozen spectral labels differ from seed {SEEDS[0]}")
        if any(as_bool(r["stage1_certified"]) != as_bool(r["numerical_success"]) for r in rows):
            raise RuntimeError(f"Seed {seed}: stage1/numerical certification ambiguity")

        by_seed[seed] = {row["test_id"]: row for row in rows}
        coord_digest = hashlib.sha256(
            "\n".join(",".join(item) for item in coords).encode("utf-8")
        ).hexdigest()
        ci0_digest = hashlib.sha256(
            "\n".join(f"{r['test_id']},{r['ci0']}" for r in rows).encode("utf-8")
        ).hexdigest()
        label_digest = hashlib.sha256(
            "\n".join(",".join(item) for item in labels).encode("utf-8")
        ).hexdigest()
        seed_audit.append(
            {
                "campaign_id": "RANDOM_SHOOT_TEST2000_V1_20261111",
                "seed": seed,
                "n_chunks": len(files),
                "n_points": len(rows),
                "coordinate_digest": coord_digest,
                "spectral_label_digest": label_digest,
                "ci0_digest": ci0_digest,
                "optimizer_success": sum(as_bool(r["optimizer_success"]) for r in rows),
                "stage1_certified": sum(as_bool(r["stage1_certified"]) for r in rows),
                "numerical_success": sum(as_bool(r["numerical_success"]) for r in rows),
                "original_joint_success": sum(as_bool(r["joint_success"]) for r in rows),
                "source_code_sha256": rows[0]["source_sha256"],
            }
        )

    for test_id in EXPECTED_IDS:
        starts = {by_seed[seed][test_id]["ci0"] for seed in SEEDS}
        if len(starts) != 3:
            raise RuntimeError(f"{test_id}: random initial values are not distinct")
    return by_seed, seed_audit


def load_rescoring(repo: Path, raw: dict[int, dict[str, dict[str, str]]]) -> tuple[dict[tuple[int, str], dict[str, str]], list[Path]]:
    mapping: dict[tuple[int, str], dict[str, str]] = {}
    paths: list[Path] = []
    for seed in SEEDS:
        path = repo / RESCORE_REL / f"rescored_random_seed{seed}.csv"
        rows = read_csv(path)
        paths.append(path)
        for row in rows:
            key = (seed, row["test_id"])
            if key in mapping:
                raise RuntimeError(f"Duplicate rescoring row: {key}")
            source = raw[seed][row["test_id"]]
            if not as_bool(source["numerical_success"]):
                raise RuntimeError(f"Rescoring applied to non-certified root: {key}")
            if as_bool(source["joint_success"]):
                raise RuntimeError(f"Rescoring applied to an original joint success: {key}")
            if not as_bool(row["v2_joint_success"]):
                raise RuntimeError(f"Rescoring row is not a corrected joint success: {key}")
            if abs(float(source["ci_pred"]) - float(row["ci_fixed"])) > 1e-8:
                raise RuntimeError(f"Rescoring changed the spectral root: {key}")
            mapping[key] = row
    if len(mapping) != 205:
        raise RuntimeError(f"Expected 205 random rescoring records, found {len(mapping)}")
    return mapping, paths


def final_metric(row: dict[str, str], rescore: dict[str, str] | None, key: str) -> float | None:
    if rescore is not None:
        return as_float(rescore.get(key))
    return as_float(row.get(key))


def analyze(
    raw: dict[int, dict[str, dict[str, str]]],
    rescoring: dict[tuple[int, str], dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pointwise: list[dict[str, Any]] = []
    combinations: list[dict[str, Any]] = []

    for order_tuple in itertools.permutations(SEEDS):
        order = "-".join(str(seed) for seed in order_tuple)
        for budget in (1, 2, 3):
            selected_rows: list[dict[str, Any]] = []
            for test_id in EXPECTED_IDS:
                cumulative_spectral = 0.0
                cumulative_solve = 0.0
                selected: dict[str, str] | None = None
                selected_seed: int | None = None
                selected_attempt: int | None = None
                for attempt, seed in enumerate(order_tuple[:budget], start=1):
                    candidate = raw[seed][test_id]
                    cumulative_spectral += float(candidate["spectral_s"])
                    cumulative_solve += float(candidate["solve_total_s"])
                    if as_bool(candidate["numerical_success"]):
                        selected = candidate
                        selected_seed = seed
                        selected_attempt = attempt
                        break
                attempts_executed = selected_attempt if selected_attempt is not None else budget
                if selected is None:
                    base = raw[order_tuple[0]][test_id]
                    result = {
                        "order": order,
                        "budget": budget,
                        "test_id": test_id,
                        "Mach": base["Mach"],
                        "eta": base["eta"],
                        "alpha": base["alpha"],
                        "attempts_executed": attempts_executed,
                        "selected_attempt": "",
                        "selected_seed": "",
                        "numerically_certified": False,
                        "original_joint_success": False,
                        "corrected_joint_success": False,
                        "rescoring_applied": False,
                        "ci_pred": "",
                        "ci_ref": "",
                        "ci_abs_err": "",
                        "ci_rel_err_reg": "",
                        "omega_abs_err": "",
                        "p_rel_original": "",
                        "q_rel_original": "",
                        "p_overlap_original": "",
                        "q_overlap_original": "",
                        "p_rel_corrected": "",
                        "q_rel_corrected": "",
                        "p_overlap_corrected": "",
                        "q_overlap_corrected": "",
                        "cumulative_spectral_s": cumulative_spectral,
                        "cumulative_solve_total_s": cumulative_solve,
                        "selected_source_file": "",
                    }
                else:
                    revised = rescoring.get((int(selected_seed), test_id))
                    original_joint = as_bool(selected["joint_success"])
                    corrected_joint = original_joint or revised is not None
                    result = {
                        "order": order,
                        "budget": budget,
                        "test_id": test_id,
                        "Mach": selected["Mach"],
                        "eta": selected["eta"],
                        "alpha": selected["alpha"],
                        "attempts_executed": attempts_executed,
                        "selected_attempt": selected_attempt,
                        "selected_seed": selected_seed,
                        "numerically_certified": True,
                        "original_joint_success": original_joint,
                        "corrected_joint_success": corrected_joint,
                        "rescoring_applied": revised is not None,
                        "ci_pred": selected["ci_pred"],
                        "ci_ref": selected["ci_ref"],
                        "ci_abs_err": selected["ci_abs_err"],
                        "ci_rel_err_reg": selected["ci_rel_err_reg"],
                        "omega_abs_err": selected["omega_abs_err"],
                        "p_rel_original": selected["p_rel"],
                        "q_rel_original": selected["q_rel"],
                        "p_overlap_original": selected["p_overlap"],
                        "q_overlap_original": selected["q_overlap"],
                        "p_rel_corrected": final_metric(selected, revised, "p_rel"),
                        "q_rel_corrected": final_metric(selected, revised, "q_rel"),
                        "p_overlap_corrected": final_metric(selected, revised, "p_overlap"),
                        "q_overlap_corrected": final_metric(selected, revised, "q_overlap"),
                        "cumulative_spectral_s": cumulative_spectral,
                        "cumulative_solve_total_s": cumulative_solve,
                        "selected_source_file": selected["__source_file"],
                    }
                pointwise.append(result)
                selected_rows.append(result)

            certified = sum(bool(r["numerically_certified"]) for r in selected_rows)
            original_joint = sum(bool(r["original_joint_success"]) for r in selected_rows)
            corrected_joint = sum(bool(r["corrected_joint_success"]) for r in selected_rows)
            summary: dict[str, Any] = {
                "order": order,
                "budget": budget,
                "n_points": len(selected_rows),
                "n_numerically_certified": certified,
                "numerical_certification_rate_pct": 100.0 * certified / len(selected_rows),
                "n_no_certified_root": len(selected_rows) - certified,
                "n_selected_attempt_1": sum(r["selected_attempt"] == 1 for r in selected_rows),
                "n_selected_attempt_2": sum(r["selected_attempt"] == 2 for r in selected_rows),
                "n_selected_attempt_3": sum(r["selected_attempt"] == 3 for r in selected_rows),
                "n_attempts_executed": sum(int(r["attempts_executed"]) for r in selected_rows),
                "mean_attempts_executed": statistics.fmean(int(r["attempts_executed"]) for r in selected_rows),
                "original_joint_success": original_joint,
                "original_joint_success_rate_pct": 100.0 * original_joint / len(selected_rows),
                "corrected_joint_success": corrected_joint,
                "corrected_joint_success_rate_pct": 100.0 * corrected_joint / len(selected_rows),
                "selected_rescored_count": sum(bool(r["rescoring_applied"]) for r in selected_rows),
            }
            for key, prefix in (
                ("ci_abs_err", "ci_abs_err"),
                ("ci_rel_err_reg", "ci_rel_err_reg"),
                ("omega_abs_err", "omega_abs_err"),
                ("p_rel_original", "p_rel_original"),
                ("q_rel_original", "q_rel_original"),
                ("p_rel_corrected", "p_rel_corrected"),
                ("q_rel_corrected", "q_rel_corrected"),
            ):
                summary.update(distribution((as_float(r[key]) for r in selected_rows), prefix))
            for key, prefix in (
                ("cumulative_spectral_s", "cumulative_spectral_s"),
                ("cumulative_solve_total_s", "cumulative_solve_total_s"),
            ):
                values = [float(r[key]) for r in selected_rows]
                summary.update(
                    {
                        f"{prefix}_total": sum(values),
                        f"{prefix}_mean": statistics.fmean(values),
                        f"{prefix}_median": quantile(values, 0.5),
                        f"{prefix}_p95": quantile(values, 0.95),
                    }
                )
            combinations.append(summary)
    return pointwise, combinations


def budget_summary(combinations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for budget in (1, 2, 3):
        rows = [r for r in combinations if int(r["budget"]) == budget]
        item: dict[str, Any] = {"budget": budget, "n_permutations": len(rows)}
        for field in (
            "numerical_certification_rate_pct",
            "original_joint_success_rate_pct",
            "corrected_joint_success_rate_pct",
            "mean_attempts_executed",
            "cumulative_solve_total_s_total",
        ):
            values = [float(r[field]) for r in rows]
            item[f"{field}_min"] = min(values)
            item[f"{field}_mean"] = statistics.fmean(values)
            item[f"{field}_max"] = max(values)
        output.append(item)
    return output


def source_entry(repo: Path, path: Path, role: str) -> dict[str, Any]:
    return {
        "role": role,
        "path": str(path.relative_to(repo)) if path.is_relative_to(repo) else str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def build_report(
    combinations: list[dict[str, Any]],
    budgets: list[dict[str, Any]],
    seed_audit: list[dict[str, Any]],
) -> str:
    lines = [
        "# Retrospective random-shooting multi-start analysis — subsonic KH",
        "",
        "## Scope and selection policy",
        "",
        "This is a post-hoc analysis of the three frozen random-seeded shooting campaigns "
        "(seeds 1234, 2345 and 3456) on the same TEST2000 coordinates. No solver, PINN or "
        "classical reference calculation was rerun.",
        "",
        "For each order and budget, selection stops at the first archived attempt with "
        "`numerical_success=True`. This flag is equivalent to `stage1_certified=True` in all "
        "6,000 source rows. The selection step does not read `ci_ref`, spectral errors, modal "
        "errors or scientific success. Original and post-hoc-corrected scientific classes are "
        "applied only after selection.",
        "",
        "Original numerical certification required a finite stage-1 mismatch below `1e-4`, "
        "a root in `[0.001,1.0]`, a successful finite stage-2 amplitude mismatch below `1e-2`, "
        "and successful modal reconstruction. In these frozen rows, the stage-1 and full "
        "numerical-success flags coincide exactly.",
        "",
        "## Source campaign audit",
        "",
        "| Seed | Rows | Numerically certified | Original joint success | Rescored | Final joint success |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    final_by_seed: dict[int, int] = {}
    rescore_by_seed: dict[int, int] = {}
    # These are filled from the single-start combination for each first seed.
    for seed in SEEDS:
        row = next(r for r in combinations if r["budget"] == 1 and r["order"].startswith(str(seed)))
        final_by_seed[seed] = int(row["corrected_joint_success"])
        rescore_by_seed[seed] = int(row["selected_rescored_count"])
    for row in seed_audit:
        seed = int(row["seed"])
        lines.append(
            f"| {seed} | {row['n_points']} | {row['numerical_success']} | "
            f"{row['original_joint_success']} | {rescore_by_seed[seed]} | {final_by_seed[seed]} |"
        )
    lines += [
        "",
        "The three campaigns contain identical TEST IDs, coordinates and labels in identical "
        "order. Their `ci0` values are distinct for every TEST point. The source totals are "
        "5,158 original joint successes and 5,363 corrected joint successes over 6,000 attempts.",
        "",
        "## Eighteen order–budget combinations",
        "",
        "| Order | Budget | Certified | No root | Selected at 1/2/3 | Original joint | Corrected joint | Mean attempts | Estimated solve time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in combinations:
        selected = f"{r['n_selected_attempt_1']}/{r['n_selected_attempt_2']}/{r['n_selected_attempt_3']}"
        lines.append(
            f"| {r['order']} | {r['budget']} | {r['n_numerically_certified']} | "
            f"{r['n_no_certified_root']} | {selected} | "
            f"{r['original_joint_success']} ({fmt(r['original_joint_success_rate_pct'])}%) | "
            f"{r['corrected_joint_success']} ({fmt(r['corrected_joint_success_rate_pct'])}%) | "
            f"{fmt(r['mean_attempts_executed'],4)} | "
            f"{fmt(r['cumulative_solve_total_s_total'],2)} |"
        )
    lines += [
        "",
        "The estimated solve time is the sum of archived `solve_total_s` values for the attempts "
        "that would have been executed before stopping. It is not a measured multi-start benchmark.",
        "",
        "## Errors of the selected solutions",
        "",
        "Modal counts can increase after rescoring because the correction supplies an extended "
        "reconstruction at the already selected, unchanged spectral root.",
        "",
        "| Order | Budget | CI abs. median/P95 | Modal n original/corrected | Corrected Ep median/P95 | Corrected Eq median/P95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in combinations:
        lines.append(
            f"| {r['order']} | {r['budget']} | "
            f"{r['ci_abs_err_median']:.4e} / {r['ci_abs_err_p95']:.4e} | "
            f"{r['p_rel_original_n']} / {r['p_rel_corrected_n']} | "
            f"{r['p_rel_corrected_median']:.4e} / {r['p_rel_corrected_p95']:.4e} | "
            f"{r['q_rel_corrected_median']:.4e} / {r['q_rel_corrected_p95']:.4e} |"
        )
    lines += [
        "",
        "## Summary by maximum budget",
        "",
        "| Budget | Numerical certification rate min/mean/max (%) | Original joint rate min/mean/max (%) | Corrected joint rate min/mean/max (%) |",
        "|---:|---:|---:|---:|",
    ]
    for r in budgets:
        lines.append(
            f"| {r['budget']} | "
            f"{fmt(r['numerical_certification_rate_pct_min'])} / {fmt(r['numerical_certification_rate_pct_mean'])} / {fmt(r['numerical_certification_rate_pct_max'])} | "
            f"{fmt(r['original_joint_success_rate_pct_min'])} / {fmt(r['original_joint_success_rate_pct_mean'])} / {fmt(r['original_joint_success_rate_pct_max'])} | "
            f"{fmt(r['corrected_joint_success_rate_pct_min'])} / {fmt(r['corrected_joint_success_rate_pct_mean'])} / {fmt(r['corrected_joint_success_rate_pct_max'])} |"
        )
    b1, b2, b3 = budgets
    lines += [
        "",
        "## Scientific interpretation",
        "",
        f"Allowing three archived starts raises numerical root availability from "
        f"{fmt(b1['numerical_certification_rate_pct_min'])}–{fmt(b1['numerical_certification_rate_pct_max'])}% "
        f"at one start to {fmt(b3['numerical_certification_rate_pct_min'])}% at three starts. "
        f"The corrected joint success rate rises from "
        f"{fmt(b1['corrected_joint_success_rate_pct_min'])}–{fmt(b1['corrected_joint_success_rate_pct_max'])}% "
        f"to {fmt(b3['corrected_joint_success_rate_pct_min'])}–{fmt(b3['corrected_joint_success_rate_pct_max'])}%. "
        "The residual order dependence at budget three is expected because the protocol retains "
        "the first numerically certified root even when it later fails the reference-based "
        "scientific criteria.",
        "",
        "The supersonic analysis used the same retrospective first-certified-stop principle, "
        "but its numerical certification, modal corrections, seeds and solver protocol are "
        "different. Its archived three-start joint rate was 85.70–85.75%; this value is a "
        "protocol comparison only and is not directly interchangeable with the subsonic rate.",
        "",
        "## Academic wording",
        "",
        "**Methods.** We retrospectively combined three independently seeded random-shooting "
        "campaigns on the same 2,000 test coordinates. For each of the six seed orders and "
        "budgets of one to three starts, evaluation stopped at the first numerically certified "
        "root; the classical reference and scientific acceptance metrics were applied only "
        "after selection.",
        "",
        f"**Results.** Increasing the budget from one to three starts raised the corrected joint "
        f"success rate from {fmt(b1['corrected_joint_success_rate_pct_min'])}–{fmt(b1['corrected_joint_success_rate_pct_max'])}% "
        f"to {fmt(b3['corrected_joint_success_rate_pct_min'])}–{fmt(b3['corrected_joint_success_rate_pct_max'])}% across seed orders, "
        "while retaining the first certified root irrespective of its subsequent spectral or modal accuracy.",
        "",
        "## Limitations",
        "",
        "- The analysis reorders stored outcomes; it is not a newly executed multi-start campaign.",
        "- The six orders are deterministic permutations, not independent statistical replicates.",
        "- The cost estimate combines archived per-attempt CPU timings and excludes orchestration overhead.",
        "- Modal rescoring changes only the post-selection scientific class and never the selected seed or root.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    raw, seed_audit = load_raw(repo)
    rescoring, rescore_paths = load_rescoring(repo, raw)
    pointwise, combinations = analyze(raw, rescoring)
    budgets = budget_summary(combinations)

    archived_audit = json.loads((repo / AUDIT_REL).read_text(encoding="utf-8"))
    if archived_audit["n_expected"] != 6000 or archived_audit["n_verified"] != 6000:
        raise RuntimeError("Frozen random-shooting audit does not certify 6000 rows")
    recorded_hashes = archived_audit["input_sha256"]
    raw_files = sorted((repo / RAW_REL).glob("random_seed*_chunk*.csv"))
    if set(recorded_hashes) != {path.name for path in raw_files}:
        raise RuntimeError("Frozen audit and local chunk inventories differ")
    for path in raw_files:
        if sha256(path) != recorded_hashes[path.name]:
            raise RuntimeError(f"Frozen random-shooting source hash mismatch: {path.name}")

    if sum(int(r["original_joint_success"]) for r in seed_audit) != 5158:
        raise RuntimeError("Original random joint-success total is not 5,158")
    corrected_single = {
        seed: next(
            r for r in combinations
            if r["budget"] == 1 and r["order"].startswith(str(seed))
        )["corrected_joint_success"]
        for seed in SEEDS
    }
    if sum(int(v) for v in corrected_single.values()) != 5363:
        raise RuntimeError("Corrected random joint-success total is not 5,363")
    if len(combinations) != 18 or len(pointwise) != 36000:
        raise RuntimeError("Unexpected multistart output cardinality")

    final_authority_rows = [
        row for row in read_csv(repo / FINAL_STATUS_REL)
        if row["method"] == "random_seeded_shooting"
    ]
    if len(final_authority_rows) != 3:
        raise RuntimeError("Final authority does not contain three random configurations")
    for row in final_authority_rows:
        seed = int(row["seed"])
        source = next(item for item in seed_audit if int(item["seed"]) == seed)
        expected = (
            int(source["original_joint_success"]),
            sum(1 for key in rescoring if key[0] == seed),
            int(corrected_single[seed]),
        )
        archived = (
            int(row["original_joint_pass"]),
            int(row["rescoring_promoted"]),
            int(row["final_joint_pass"]),
        )
        if archived != expected or int(row["master_joint_pass"]) != expected[2]:
            raise RuntimeError(f"Final authority mismatch for seed {seed}: {archived} != {expected}")

    # Complete the seed audit only after the final-classification check.
    for row in seed_audit:
        seed = int(row["seed"])
        row["rescored_promotions"] = sum(1 for key in rescoring if key[0] == seed)
        row["corrected_joint_success"] = int(corrected_single[seed])

    source_paths = sorted((repo / RAW_REL).glob("random_seed*_chunk*.csv"))
    source_paths += rescore_paths
    source_paths += [repo / RAW_REL / "run_test.py", repo / AUDIT_REL, repo / FINAL_STATUS_REL]
    sources = [
        source_entry(
            repo,
            path,
            "raw random-shooting chunk" if "chunk" in path.name
            else "modal rescoring" if path.name.startswith("rescored_random")
            else "protocol or frozen audit",
        )
        for path in source_paths
    ]
    supersonic = Path(
        "/Users/emma.grospellier/Documents/KH_ARTICLE_SUPERSONIC/"
        "07_SHOOTING_BENCHMARK/COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/"
        "RANDOM_MULTISTART_SUMMARY.csv"
    )
    if supersonic.is_file():
        sources.append(source_entry(repo, supersonic, "supersonic methodological comparison only"))

    source_manifest = {
        "schema": "KH_SUBSONIC_RANDOM_MULTISTART_POSTHOC_SOURCES_V1",
        "analysis_type": "retrospective; no shooting or neural inference executed",
        "raw_campaign_id": "RANDOM_SHOOT_TEST2000_V1_20261111",
        "posthoc_campaign_id": "MODAL_COVERAGE_RESCORING_V3_20261113",
        "final_authority": str(FINAL_STATUS_REL),
        "seeds": list(SEEDS),
        "n_test_points": 2000,
        "n_raw_attempts": 6000,
        "selection_policy": "first archived numerical_success=True in the requested seed order and budget",
        "reference_used_for_selection": False,
        "posthoc_rescoring_used_for_selection": False,
        "certification_definition": {
            "stage1": "finite mismatch < 1e-4 and ci in [0.001, 1.0]",
            "stage2": "successful finite amplitude mismatch < 1e-2",
            "reconstruction": "modal reconstruction completed",
            "archived_equivalence": "stage1_certified equals numerical_success for all 6000 source rows",
        },
        "sources": sources,
    }
    controls = {
        "schema": "KH_SUBSONIC_RANDOM_MULTISTART_POSTHOC_CONTROLS_V1",
        "status": "PASS",
        "checks": {
            "three_seeds": list(raw) == list(SEEDS),
            "rows_per_seed": {str(seed): len(raw[seed]) for seed in SEEDS},
            "identical_test_ids_and_coordinates": True,
            "identical_frozen_spectral_labels": True,
            "distinct_ci0_per_test": True,
            "all_60_archived_chunk_sha256_match": True,
            "stage1_certified_equals_numerical_success": True,
            "original_joint_success_6000": 5158,
            "corrected_joint_success_6000": 5363,
            "random_rescoring_promotions": len(rescoring),
            "permutations": 6,
            "budgets": [1, 2, 3],
            "combination_rows": len(combinations),
            "pointwise_rows": len(pointwise),
            "reference_used_for_selection": False,
            "posthoc_rescoring_used_for_selection": False,
            "final_authority_matches_seed_counts": True,
        },
    }
    results_json = {
        "schema": "KH_SUBSONIC_RANDOM_MULTISTART_POSTHOC_RESULTS_V1",
        "method": "retrospective first-numerically-certified selection",
        "combination_results": combinations,
        "budget_summary": budgets,
    }

    write_csv(out / "MULTISTART_COMBINATIONS.csv", combinations)
    write_csv(out / "MULTISTART_BUDGET_SUMMARY.csv", budgets)
    write_csv(out / "MULTISTART_POINTWISE.csv", pointwise)
    write_csv(out / "SOURCE_CAMPAIGN_AUDIT.csv", seed_audit)
    (out / "SOURCE_MANIFEST.json").write_text(json.dumps(source_manifest, indent=2) + "\n", encoding="utf-8")
    (out / "CONTROL_CHECKS.json").write_text(json.dumps(controls, indent=2) + "\n", encoding="utf-8")
    (out / "RESULTS.json").write_text(json.dumps(results_json, indent=2) + "\n", encoding="utf-8")
    (out / "REPORT.md").write_text(build_report(combinations, budgets, seed_audit), encoding="utf-8")
    output_paths = [
        ("analyze_random_multistart.py", Path(__file__).resolve()),
        ("MULTISTART_COMBINATIONS.csv", out / "MULTISTART_COMBINATIONS.csv"),
        ("MULTISTART_BUDGET_SUMMARY.csv", out / "MULTISTART_BUDGET_SUMMARY.csv"),
        ("MULTISTART_POINTWISE.csv", out / "MULTISTART_POINTWISE.csv"),
        ("SOURCE_CAMPAIGN_AUDIT.csv", out / "SOURCE_CAMPAIGN_AUDIT.csv"),
        ("SOURCE_MANIFEST.json", out / "SOURCE_MANIFEST.json"),
        ("CONTROL_CHECKS.json", out / "CONTROL_CHECKS.json"),
        ("RESULTS.json", out / "RESULTS.json"),
        ("REPORT.md", out / "REPORT.md"),
    ]
    with (out / "OUTPUT_SHA256.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["path", "size_bytes", "sha256"])
        for label, path in output_paths:
            writer.writerow([label, path.stat().st_size, sha256(path)])
    print(json.dumps({"status": "PASS", "out": str(out), "checks": controls["checks"]}, indent=2))


if __name__ == "__main__":
    main()
