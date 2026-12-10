#!/usr/bin/env python3
"""Build the manuscript-audit statistics from frozen repository artefacts only.

This script performs tabular post-processing.  It does not import a model, load a
checkpoint, run inference, invoke a classical solver, or alter source results.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "DOCUMENTATION/MANUSCRIPT_AUDITS/SUPERSONIC_RESULTS_STATISTICS.csv"

ATLAS_FILES = {
    "REFERENCE": ROOT / "04_RESULTS/REFERENCE/POINTWISE_FIX1_2000.csv",
    "SEED_2345": ROOT / "04_RESULTS/SEED_2345/POINTWISE_FIX1_2000.csv",
    "SEED_3456": ROOT / "04_RESULTS/SEED_3456/POINTWISE_FIX1_2000.csv",
}
ROBUSTNESS = ROOT / "04_RESULTS/ROBUSTNESS/POINTWISE_SEED_COMPARISON_2000.csv"
SHOOTING = ROOT / "07_SHOOTING_BENCHMARK/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv"
DIRECT_TIMING = ROOT / "07_SHOOTING_BENCHMARK/DIRECT_TIMING_V1/ALL_POINTWISE_6000.csv"
MULTISTART = ROOT / "07_SHOOTING_BENCHMARK/COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/RANDOM_MULTISTART_SUMMARY.csv"
F04 = ROOT / "09_ARTICLE_ASSETS/FIGURES/F04/data/F04_PREDECLARED_CASES_AND_EXISTING_METRICS.csv"
ABLATIONS = ROOT / "05_ABLATIONS/FIX1_COMPARABLE_RESULTS.csv"
FOCUS5 = ROOT / "08_RUNTIME/WORK/KH_SUP_FOCUS5_ABLATIONS_V1_20261130/EVAL_REF2000_S5S8_V1/SUMMARY_6_S5S8.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


rows: list[dict[str, object]] = []


def add(section: str, dataset: str, scope: str, group: str, metric: str,
        statistic: str, value: object, n: int | float | None, unit: str,
        source: Path, note: str = "") -> None:
    rows.append({
        "section": section,
        "dataset": dataset,
        "scope": scope,
        "group": group,
        "metric": metric,
        "statistic": statistic,
        "value": value,
        "n": n,
        "unit": unit,
        "source_path": source.relative_to(ROOT).as_posix(),
        "source_sha256": sha256(source),
        "note": note,
    })


def summarize(series: pd.Series, *, lower_tail: bool = False) -> dict[str, float]:
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    out = {
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "minimum": float(np.min(x)),
        "maximum": float(np.max(x)),
    }
    out["p05" if lower_tail else "p95"] = float(np.quantile(x, 0.05 if lower_tail else 0.95))
    return out


def add_series(section: str, dataset: str, scope: str, group: str, metric: str,
               series: pd.Series, unit: str, source: Path, *, lower_tail: bool = False,
               note: str = "") -> None:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    for stat, value in summarize(clean, lower_tail=lower_tail).items():
        add(section, dataset, scope, group, metric, stat, value, len(clean), unit, source, note)


# B1/B2/B4: three direct atlases, global and per-expert results.
for atlas, path in ATLAS_FILES.items():
    frame = pd.read_csv(path)
    frame["s8_pass"] = frame["modal_pass"].astype(int)
    for scope, mask in (("all_predictions", np.ones(len(frame), dtype=bool)),
                        ("joint_successes", frame["joint_pass"].eq(1))):
        subset = frame.loc[mask]
        for metric in ("cr_abs_error", "ci_abs_error", "cr_relative_error",
                       "ci_relative_error", "omega_i_abs_error", "p_rel_l2"):
            add_series("direct_accuracy", atlas, scope, "ALL", metric, subset[metric],
                       "dimensionless", path)
        for metric in ("p_overlap", "dp_overlap"):
            add_series("direct_accuracy", atlas, scope, "ALL", metric, subset[metric],
                       "dimensionless", path, lower_tail=True)
    for flag in ("s5_pass", "s8_pass", "joint_pass"):
        count = int(frame[flag].sum())
        add("direct_success", atlas, "all_predictions", "ALL", flag, "count", count,
            len(frame), "targets", path)
        add("direct_success", atlas, "all_predictions", "ALL", flag, "rate", count / len(frame),
            len(frame), "fraction", path)
    add("direct_accuracy", atlas, "all_predictions", "ALL", "dp_relative_l2", "availability",
        "NOT_RECORDED", len(frame), "n/a", path,
        "The frozen pointwise schema stores dp_overlap but no derivative relative-L2 error.")
    patterns = frame.assign(pattern=frame["s5_pass"].astype(str) + frame["s8_pass"].astype(str))
    for pattern, count in patterns["pattern"].value_counts().sort_index().items():
        add("direct_success", atlas, "all_predictions", "ALL", "s5_s8_pattern", pattern,
            int(count), len(frame), "targets", path, "pattern order: S5,S8")
    for parent, group in frame.groupby("parent", sort=True):
        for flag in ("s5_pass", "s8_pass", "joint_pass"):
            count = int(group[flag].sum())
            add("direct_by_expert", atlas, "all_predictions", parent, flag, "count", count,
                len(group), "targets", path)
            add("direct_by_expert", atlas, "all_predictions", parent, flag, "rate", count / len(group),
                len(group), "fraction", path)
    # Exact non-exclusive S5 criteria reconstructed from the frozen threshold definitions.
    criteria = {
        "CR_ABS": frame.cr_abs_error > 0.01,
        "CR_REG": frame.cr_abs_error / frame.cr_ref.abs().clip(lower=0.05) > 0.10,
        "CI_ABS": frame.ci_abs_error > 0.01,
        "CI_REG": frame.ci_abs_error / frame.ci_ref.abs().clip(lower=0.05) > 0.10,
        "OMEGA": frame.omega_i_abs_error > 0.002,
    }
    for criterion, failed in criteria.items():
        add("s5_violations", atlas, "all_predictions", "ALL", criterion, "count",
            int(failed.sum()), len(frame), "targets", path,
            "non-exclusive criterion violation")
    signatures = pd.Series(["+".join(k for k, failed in criteria.items() if bool(failed.iloc[i])) or "PASS"
                            for i in range(len(frame))])
    for signature, count in signatures.value_counts().sort_index().items():
        add("s5_intersections", atlas, "all_predictions", "ALL", "violation_signature",
            signature, int(count), len(frame), "targets", path, "exclusive signature")
    failures = frame.loc[frame.joint_pass.eq(0)]
    if len(failures):
        for metric in ("Mach", "alpha", "ci_ref"):
            add_series("failure_location", atlas, "joint_failures", "ALL", metric,
                       failures[metric], "dimensionless", path)


# Eight joint-success patterns across the same 2,000 target identifiers.
rob = pd.read_csv(ROBUSTNESS)
rob["three_atlas_pattern"] = (rob.reference_joint.astype(str) + rob.seed2345_joint.astype(str)
                               + rob.seed3456_joint.astype(str))
for pattern, count in rob.three_atlas_pattern.value_counts().sort_index().items():
    add("robustness", "THREE_ATLASES", "same_2000_targets", "ALL",
        "joint_pattern_reference_2345_3456", pattern, int(count), len(rob), "targets", ROBUSTNESS)
for parent, group in rob.groupby("parent", sort=True):
    for pattern, count in group.three_atlas_pattern.value_counts().sort_index().items():
        add("robustness_by_expert", "THREE_ATLASES", "same_2000_targets", parent,
            "joint_pattern_reference_2345_3456", pattern, int(count), len(group), "targets", ROBUSTNESS)
for metric in ("abs_delta_cr_between_seeds", "abs_delta_ci_between_seeds"):
    add_series("seed_dispersion", "SEED_2345_vs_SEED_3456", "same_2000_targets", "ALL",
               metric, rob[metric], "dimensionless", ROBUSTNESS)


# B5/B7: six shooting campaigns and paired direct-to-shooting transitions.
shoot = pd.read_csv(SHOOTING)
for config, group in shoot.groupby("configuration", sort=True):
    for metric, series in {
        "attempts": pd.Series(np.ones(len(group))),
        "root_converged": group.root_converged,
        "s5_pass": group.s5_pass,
        "modal_certified": group.modal_status.eq("EVALUATED"),
        "s8_pass": group.modal_pass.fillna(0),
        "joint_pass": group.joint_pass.fillna(0),
        "modal_uncertified": group.modal_status.eq("RECONSTRUCTION_NOT_CERTIFIED"),
        "no_converged_root": group.modal_status.eq("NO_CONVERGED_ROOT"),
    }.items():
        add("shooting_counts", config, "all_attempts", "ALL", metric, "count",
            int(series.sum()), len(group), "attempts", SHOOTING)
    for status, count in group.spectral_status.value_counts(dropna=False).sort_index().items():
        add("shooting_status", config, "all_attempts", "ALL", "spectral_status", str(status),
            int(count), len(group), "attempts", SHOOTING)
    for status, count in group.modal_status.value_counts(dropna=False).sort_index().items():
        add("shooting_status", config, "all_attempts", "ALL", "modal_status", str(status),
            int(count), len(group), "attempts", SHOOTING)
    assessable = group.loc[group.modal_status.eq("EVALUATED")]
    for scope, subset in (("modal_evaluable", assessable),
                          ("joint_successes", group.loc[group.joint_pass.eq(1)])):
        if len(subset):
            for metric in ("cr_abs_error", "ci_abs_error", "cr_relative_error",
                           "ci_relative_error", "omega_i_abs_error", "p_rel_l2"):
                add_series("shooting_accuracy", config, scope, "ALL", metric, subset[metric],
                           "dimensionless", SHOOTING)
            for metric in ("p_overlap", "dp_overlap"):
                add_series("shooting_accuracy", config, scope, "ALL", metric, subset[metric],
                           "dimensionless", SHOOTING, lower_tail=True)
    for scope, subset in (("all_attempts", group),
                          ("joint_successes", group.loc[group.joint_pass.eq(1)])):
        for metric in ("spectral_pipeline_seconds", "modal_seconds", "total_pipeline_seconds",
                       "n_objective_calls"):
            add_series("shooting_timing", config, scope, "ALL", metric, subset[metric],
                       "seconds" if "seconds" in metric else "calls", SHOOTING)
    if config.startswith("PINN_SEEDED"):
        paired = group.assign(direct=group.direct_joint_pass.astype(int), shooting=group.joint_pass.astype(int))
        paired["transition"] = paired.direct.astype(str) + paired.shooting.astype(str)
        for transition, count in paired.transition.value_counts().sort_index().items():
            add("direct_to_shooting", config, "same_targets_same_atlas", "ALL",
                "joint_transition_direct_shooting", transition, int(count), len(group), "targets", SHOOTING,
                "00 neither; 10 direct only; 01 shooting only; 11 both")

for method, group in shoot.groupby("method", sort=True):
    for metric in ("root_converged", "s5_pass", "modal_pass", "joint_pass"):
        add("shooting_method_counts", method, "pooled_three_campaigns", "ALL", metric, "count",
            int(group[metric].fillna(0).sum()), len(group), "attempts", SHOOTING)
    for scope, subset in (("all_attempts", group),
                          ("joint_successes", group.loc[group.joint_pass.eq(1)])):
        for metric in ("spectral_pipeline_seconds", "modal_seconds", "total_pipeline_seconds",
                       "n_objective_calls"):
            add_series("shooting_method_timing", method, scope, "ALL", metric, subset[metric],
                       "seconds" if "seconds" in metric else "calls", SHOOTING)
    total_compute = float(group.total_pipeline_seconds.sum())
    successes = int(group.joint_pass.fillna(0).sum())
    add("shooting_method_timing", method, "all_attempts", "ALL", "aggregate_compute", "sum",
        total_compute, len(group), "seconds", SHOOTING)
    add("shooting_method_timing", method, "all_attempts", "ALL", "compute_per_joint_success", "ratio",
        total_compute / successes, successes, "seconds/success", SHOOTING)
    add("shooting_accuracy", method, "modal_evaluable", "ALL", "dp_relative_l2", "availability",
        "NOT_RECORDED", int(group.modal_status.eq("EVALUATED").sum()), "n/a", SHOOTING,
        "The frozen pointwise schema stores dp_overlap but no derivative relative-L2 error.")


# Warm direct timings, including pooled and per-atlas summaries.
timing = pd.read_csv(DIRECT_TIMING)
for atlas, group in [("POOLED", timing), *list(timing.groupby("atlas", sort=True))]:
    for scope, subset in (("all_attempts", group),
                          ("joint_successes", group.loc[group.frozen_joint_pass.eq(1)])):
        for metric in ("spectral_seconds", "modal_seconds", "total_seconds"):
            add_series("direct_timing", str(atlas), scope, "ALL", metric, subset[metric], "seconds", DIRECT_TIMING)
    total_compute = float(group.total_seconds.sum())
    successes = int(group.frozen_joint_pass.sum())
    add("direct_timing", str(atlas), "all_attempts", "ALL", "aggregate_compute", "sum",
        total_compute, len(group), "seconds", DIRECT_TIMING)
    add("direct_timing", str(atlas), "all_attempts", "ALL", "compute_per_joint_success", "ratio",
        total_compute / successes, successes, "seconds/success", DIRECT_TIMING)

# Comparable pooled speed ratios. These are ratios of like summary statistics,
# not pointwise paired timing ratios.
direct_pool = timing
direct_stats = {"mean": direct_pool.total_seconds.mean(),
                "median": direct_pool.total_seconds.median(),
                "p95": direct_pool.total_seconds.quantile(0.95)}
for method, group in shoot.groupby("method", sort=True):
    method_stats = {"mean": group.total_pipeline_seconds.mean(),
                    "median": group.total_pipeline_seconds.median(),
                    "p95": group.total_pipeline_seconds.quantile(0.95)}
    for stat in ("mean", "median", "p95"):
        add("timing_speedup", method, "pooled_three_campaigns_vs_direct_pooled", "ALL",
            "total_time_ratio_to_direct", stat, float(method_stats[stat] / direct_stats[stat]),
            len(group), "x", SHOOTING,
            "shooting summary divided by direct warm-CPU summary; direct source is DIRECT_TIMING_V1")
    shoot_cost = float(group.total_pipeline_seconds.sum()) / int(group.joint_pass.fillna(0).sum())
    direct_cost = float(timing.total_seconds.sum()) / int(timing.frozen_joint_pass.sum())
    add("timing_speedup", method, "pooled_three_campaigns_vs_direct_pooled", "ALL",
        "compute_per_joint_success_ratio_to_direct", "ratio", shoot_cost / direct_cost,
        int(group.joint_pass.fillna(0).sum()), "x", SHOOTING,
        "shooting cost/success divided by direct cost/success; direct source is DIRECT_TIMING_V1")


# Retrospective random multi-start: all 18 order/budget rows, plus budget ranges.
multi = pd.read_csv(MULTISTART)
for row in multi.itertuples(index=False):
    for metric in ("joint_pass", "joint_pct", "mean_attempts", "mean_seconds", "median_seconds",
                   "p95_seconds", "compute_seconds_per_joint_success"):
        add("random_multistart", f"ORDER_{row.order}", f"budget_{row.budget}", "ALL", metric,
            "value", getattr(row, metric), row.n, "count" if metric == "joint_pass" else
            ("percent" if metric == "joint_pct" else "seconds"), MULTISTART,
            "six orderings reuse the same three single-start campaigns")
for budget, group in multi.groupby("budget", sort=True):
    for metric in ("joint_pass", "joint_pct", "mean_attempts", "mean_seconds", "median_seconds",
                   "p95_seconds", "compute_seconds_per_joint_success"):
        add("random_multistart_range", "SIX_ORDERS", f"budget_{budget}", "ALL", metric,
            "minimum", float(group[metric].min()), len(group), "various", MULTISTART)
        add("random_multistart_range", "SIX_ORDERS", f"budget_{budget}", "ALL", metric,
            "maximum", float(group[metric].max()), len(group), "various", MULTISTART)


# F04 predeclared cases: copy each source field as a traceable statistic.
cases = pd.read_csv(F04)
for row in cases.itertuples(index=False):
    for metric in ("Mach", "alpha", "cr_ref", "ci_ref", "cr_pred", "ci_pred", "cr_abs_error",
                   "ci_abs_error", "cr_relative_error", "ci_relative_error", "omega_i_abs_error",
                   "s5_pass", "modal_pass", "p_rel_l2", "p_overlap", "dp_overlap", "joint_pass"):
        add("f04_cases", "REFERENCE", "predeclared_without_new_inference", f"target_{row.target_id}",
            metric, "value", getattr(row, metric), 1, "dimensionless", F04,
            f"expert={row.parent}; checkpoint={row.selected_checkpoint_name}")


# FIX1-comparable and focused-development ablation summaries are retained verbatim.
abl = pd.read_csv(ABLATIONS)
for row in abl.itertuples(index=False):
    for metric in ("s5_pass", "s8_pass", "joint_pass", "s5_pct", "s8_pct", "joint_pct"):
        add("ablation_fix1", str(row.atlas_or_variant), str(row.scope), str(row.parent), metric,
            "reported", getattr(row, metric), int(row.n_targets), "count" if metric.endswith("pass") else "percent",
            ABLATIONS, f"candidate={row.candidate}; protocol={row.evaluation_protocol}")
focus = pd.read_csv(FOCUS5)
for row in focus.itertuples(index=False):
    for metric in ("old_s5", "new_s5", "baseline_joint", "new_joint", "delta_joint",
                   "recovered_joint", "regressed_joint", "same_seed_control_joint",
                   "delta_vs_same_seed_control"):
        add("ablation_focus5", str(row.candidate), "development_REF2000", str(row.parent), metric,
            "reported", getattr(row, metric), int(row.n), "targets", FOCUS5,
            f"same_seed_control={row.same_seed_control}")


out = pd.DataFrame(rows)
out = out[["section", "dataset", "scope", "group", "metric", "statistic", "value", "n", "unit",
           "source_path", "source_sha256", "note"]]
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUTPUT, index=False)
print(f"wrote {len(out)} rows to {OUTPUT}")
