#!/usr/bin/env python3
"""Build the active claim-to-evidence register from frozen tabular releases.

This is a read-only aggregation utility. It reads existing CSV/JSON rows,
computes file hashes and writes a compact index; it does not rerun scoring or
alter scientific outputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "documentation/publication"
FIELDS = [
    "claim_id", "manuscript_version", "section", "table_or_figure", "regime",
    "campaign_id", "source_release", "evaluation_population", "unique_coordinates",
    "configuration", "method", "result_column", "result_value", "attempts", "denominator",
    "filter_id", "metric_version", "threshold", "alignment_and_mask", "units",
    "source_path", "source_sha256", "scoring_script", "scoring_sha256",
    "output_path", "output_sha256", "run_or_receipt", "evidence_grade",
    "verification_level", "caveats", "status",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(relative: str) -> list[dict[str, str]]:
    with (ROOT / relative).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def source_hash(relative: str) -> str:
    path = ROOT / relative
    if not relative or not path.is_file():
        return ""
    return sha256(path)


def summary_row(relative: str, **filters: str) -> dict[str, str]:
    rows = [row for row in read_csv(relative) if all(row.get(k) == v for k, v in filters.items())]
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {relative} for {filters}, got {len(rows)}")
    return rows[0]


def distinct_count(relative: str, *, filters: dict[str, str], key: str) -> int:
    rows = read_csv(relative)
    selected = [row for row in rows if all(row.get(k) == v for k, v in filters.items())]
    return len({row[key] for row in selected})


def frozen_population_counts() -> dict[str, int]:
    """Derive coordinate populations from frozen pointwise records.

    Summary rows count repeated configuration/seed attempts.  The register's
    ``unique_coordinates`` field is instead derived from target IDs in the
    pointwise records, and these assertions make the correction reproducible.
    """
    reference = "documentation/complementary_scientific_validation/KH_P2_REFERENCE_RELEASE_V1/REFERENCE_POINTWISE.csv"
    direct_pointwise = "documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/P2_DIRECT_POINTWISE_12000.csv"
    pinn_pointwise = "documentation/complementary_scientific_validation/KH_P2_PINN_SCORING_V1/POINTWISE.csv"
    classic_pointwise = "documentation/complementary_scientific_validation/KH_P2_CLASSIC_SCORING_V1/POINTWISE.csv"
    historical_sub = "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/T2_CLASSICAL/HISTORICAL_POINTWISE/SUB_PINN_SEEDED.csv"
    historical_random_sub = "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/T2_CLASSICAL/HISTORICAL_POINTWISE/SUB_RANDOM_SEEDED.csv"
    historical_sup = "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/T2_CLASSICAL/HISTORICAL_POINTWISE/SUP_ALL_POINTWISE.csv"
    classic_rows = read_csv(classic_pointwise)
    random_sub = len({row["test_id"] for row in classic_rows if row["regime"] == "subsonic" and row["method"].startswith("random") and row["scoring_primary"] == "1"})
    random_sup = len({row["test_id"] for row in classic_rows if row["regime"] == "supersonic" and row["method"].startswith("random") and row["scoring_primary"] == "1"})
    counts = {
        "reference_sub": distinct_count(reference, filters={"regime": "SUB"}, key="target_id"),
        "reference_sup_rows": distinct_count(reference, filters={"regime": "SUP"}, key="target_id"),
        "reference_sup_primary": distinct_count(reference, filters={"regime": "SUP", "scoring_primary": "1"}, key="target_id"),
        "reference_sup_conservative": distinct_count(reference, filters={"regime": "SUP", "scoring_conservative": "1"}, key="target_id"),
        "independent_sub_direct": distinct_count(direct_pointwise, filters={"regime": "subsonic", "scoring_primary": "1"}, key="target_id"),
        "independent_sup_direct": distinct_count(direct_pointwise, filters={"regime": "supersonic", "scoring_primary": "1"}, key="target_id"),
        "independent_sub_pinn": distinct_count(pinn_pointwise, filters={"regime": "subsonic", "scoring_primary": "1"}, key="test_id"),
        "independent_sup_pinn": distinct_count(pinn_pointwise, filters={"regime": "supersonic", "scoring_primary": "1"}, key="test_id"),
        "independent_sub_random": random_sub,
        "independent_sup_random": random_sup,
        "independent_sub_nearest": distinct_count(classic_pointwise, filters={"regime": "subsonic", "method": "nearest_anchor", "scoring_primary": "1"}, key="test_id"),
        "independent_sub_idw": distinct_count(classic_pointwise, filters={"regime": "subsonic", "method": "idw", "scoring_primary": "1"}, key="test_id"),
        "independent_sup_nearest": distinct_count(classic_pointwise, filters={"regime": "supersonic", "method": "nearest_anchor", "scoring_primary": "1"}, key="test_id"),
        "independent_sup_idw": distinct_count(classic_pointwise, filters={"regime": "supersonic", "method": "idw", "scoring_primary": "1"}, key="test_id"),
        "historical_sub": distinct_count(historical_sub, filters={}, key="test_id"),
        "historical_sup": distinct_count(historical_sup, filters={}, key="target_id"),
    }
    expected = {
        "reference_sub": 1000, "reference_sup_rows": 1000, "reference_sup_primary": 999,
        "reference_sup_conservative": 988, "independent_sub_direct": 1000,
        "independent_sup_direct": 999, "independent_sub_pinn": 1000,
        "independent_sup_pinn": 999, "independent_sub_random": 1000,
        "independent_sup_random": 999, "independent_sub_nearest": 1000,
        "independent_sub_idw": 1000, "independent_sup_nearest": 999,
        "independent_sup_idw": 999, "historical_sub": 2000, "historical_sup": 2000,
    }
    if counts != expected:
        raise ValueError(f"Frozen population mismatch: observed={counts}; expected={expected}")
    return counts


def make_row(
    claim_id: str,
    *,
    source: str,
    regime: str,
    campaign: str,
    population: str,
    configuration: str,
    method: str,
    result_column: str,
    result_value: object = "",
    attempts: object,
    denominator: object,
    unique_coordinates: object,
    filter_id: str,
    threshold: str,
    scoring_script: str = "",
    output: str = "",
    run_or_receipt: str = "",
    evidence_grade: str = "archived_release",
    verification_level: str = "EVIDENCE_PRESENT;HASH_VERIFIED",
    caveats: str = "",
    status: str = "VERIFIED_FROM_FROZEN_ROWS",
    metric_version: str = "source-defined joint acceptance",
    alignment_and_mask: str = "source-defined; see release README",
    units: str = "count / proportion",
) -> dict[str, str]:
    return {
        "claim_id": claim_id,
        "manuscript_version": "external manuscript snapshot; not imported",
        "section": "",
        "table_or_figure": "",
        "regime": regime,
        "campaign_id": campaign,
        "source_release": campaign,
        "evaluation_population": population,
        "unique_coordinates": str(unique_coordinates),
        "configuration": configuration,
        "method": method,
        "result_column": result_column,
        "result_value": str(result_value),
        "attempts": str(attempts),
        "denominator": str(denominator),
        "filter_id": filter_id,
        "metric_version": metric_version,
        "threshold": threshold,
        "alignment_and_mask": alignment_and_mask,
        "units": units,
        "source_path": source,
        "source_sha256": source_hash(source),
        "scoring_script": scoring_script,
        "scoring_sha256": source_hash(scoring_script),
        "output_path": output,
        "output_sha256": source_hash(output),
        "run_or_receipt": run_or_receipt,
        "evidence_grade": evidence_grade,
        "verification_level": verification_level,
        "caveats": caveats,
        "status": status,
    }


def aggregate(rows: Iterable[dict[str, str]], *, prefix: str, value: str) -> tuple[int, int, int]:
    selected = [row for row in rows if row["configuration"].startswith(prefix)]
    if not selected:
        raise ValueError(f"No rows match {prefix}")
    return (
        sum(int(row["n"]) for row in selected),
        sum(int(row[value]) for row in selected),
        int(selected[0].get("n_distinct_coordinates", selected[0]["n"])),
    )


def main() -> None:
    counts = frozen_population_counts()
    direct = "documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/SUMMARY.csv"
    pinn = "documentation/complementary_scientific_validation/KH_P2_PINN_SCORING_V1/SUMMARY.csv"
    classic = "documentation/complementary_scientific_validation/KH_P2_CLASSIC_SCORING_V1/SUMMARY.csv"
    p9 = "documentation/complementary_scientific_validation/KH_P9_FINAL_SCORING_V1/SUMMARY.csv"
    reference = "documentation/complementary_scientific_validation/KH_P2_REFERENCE_RELEASE_V1/REFERENCE_POINTWISE.csv"
    timing_stats = "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/CONSOLIDATED_RESULTS/tables/TIMING_STATISTICS_MS.csv"
    timing_report = "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/T0_HISTORICAL_AUDIT/T0_TIMING_AUDIT_REPORT.md"
    t1_points = "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/CONSOLIDATED_RESULTS/tables/T1_POINT_MEDIANS_SECONDS.csv"
    t2_points = "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/CONSOLIDATED_RESULTS/tables/T2_SUB_POINT_MEDIANS_SECONDS.csv"
    historical_outcomes = "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/CONSOLIDATED_RESULTS/tables/HISTORICAL_OUTCOMES.csv"
    historical_sub = "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/T2_CLASSICAL/HISTORICAL_POINTWISE/SUB_PINN_SEEDED.csv"
    historical_random_sub = "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/T2_CLASSICAL/HISTORICAL_POINTWISE/SUB_RANDOM_SEEDED.csv"
    historical_sup = "documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/T2_CLASSICAL/HISTORICAL_POINTWISE/SUP_ALL_POINTWISE.csv"
    classic_readme = "documentation/complementary_scientific_validation/KH_P2_CLASSIC_SCORING_V1/README.md"
    robustness = "supersonic/evaluation/results/ROBUSTNESS/ROBUSTNESS_REPORT.json"
    ablation = "supersonic/evaluation/results/TARGETED_ABLATIONS/POINTWISE_COMPARISON_135.csv"
    rows: list[dict[str, str]] = []

    for regime, method, cfg, population, raw, expected_key in [
        ("subsonic", "direct PINN", "ALL", "historical C1 evaluation coordinates", historical_sub, "historical_sub"),
        ("supersonic", "direct PINN", "ALL", "historical FIX1 evaluation coordinates", historical_sup, "historical_sup"),
    ]:
        row = summary_row(direct, population="scoring_primary", regime=regime, configuration=cfg)
        rows.append(make_row(
            f"HISTORICAL_{regime.upper()}_DIRECT", source=direct, regime=regime,
            campaign="P2_DIRECT_SCORING_V1", population=population, configuration=cfg,
            method=method, result_column="historical_joint", result_value=row["historical_joint"], attempts=row["historical_n"],
            denominator=row["historical_n"], unique_coordinates=counts[expected_key],
            filter_id="population=scoring_primary;historical_n/joint", threshold="historical source-defined",
            scoring_script="documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/score_p2_direct.py",
            output=raw,
            caveats=f"The summary's repeated attempts were checked against the frozen historical pointwise table ({counts[expected_key]} unique target IDs) for coordinate-population verification; the result value remains the P2 direct summary and this is not an independent post-freeze population.",
        ))

    direct_rows = read_csv(direct)
    sub_n, sub_joint, _ = aggregate(
        [r for r in direct_rows if r["population"] == "scoring_primary" and r["regime"] == "subsonic"],
        prefix="N720_", value="joint"
    )
    rows.append(make_row(
        "INDEPENDENT_SUBSONIC_DIRECT_CANONICAL_BUDGET", source=direct, regime="subsonic",
        campaign="P2_DIRECT_SCORING_V1", population="independent Sobol primary; canonical N720 budget",
        configuration="N720_seed1234+N720_seed2345+N720_seed3456", method="direct PINN",
        result_column="joint", result_value=sub_joint, attempts=sub_n, denominator=sub_n,
        unique_coordinates=counts["independent_sub_direct"],
        filter_id="population=scoring_primary;regime=subsonic;configuration starts N720_",
        threshold="source-defined strict", scoring_script="documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/score_p2_direct.py",
        caveats="Nine-configuration aggregate is distinct: 8,939/9,000; repeated coordinates across configurations are not IID samples.",
    ))
    for regime, source, script, method, cfg, pop, value, key in [
        ("subsonic", pinn, "documentation/complementary_scientific_validation/KH_P2_PINN_SCORING_V1/score_p2_pinn.py", "PINN-seeded shooting", "ALL", "independent Sobol primary", "joint", "independent_sub_pinn"),
        ("supersonic", direct, "documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/score_p2_direct.py", "direct PINN", "ALL", "independent Sobol primary", "joint", "independent_sup_direct"),
        ("supersonic", pinn, "documentation/complementary_scientific_validation/KH_P2_PINN_SCORING_V1/score_p2_pinn.py", "PINN-seeded shooting", "ALL", "independent Sobol primary", "joint", "independent_sup_pinn"),
    ]:
        filters = {"population": "scoring_primary", "regime": regime, "configuration": cfg}
        if source == pinn:
            filters["threshold"] = "strict"
        row = summary_row(source, **filters)
        rows.append(make_row(
            f"INDEPENDENT_{regime.upper()}_{method.upper().replace(' ', '_')}", source=source,
            regime=regime, campaign=Path(source).parent.name, population=pop, configuration=cfg,
            method=method, result_column=value, result_value=row["joint"], attempts=row["n"], denominator=row["n"],
            unique_coordinates=counts[key],
            filter_id="population=scoring_primary;configuration=ALL", threshold=row.get("threshold", "source-defined strict"),
            scoring_script=script,
            caveats="SUP primary has 999 scorable coordinates; P2_SUP_0571 is retained ambiguous and not substituted." if regime == "supersonic" else "Three 1,000-coordinate N720 evaluations share the same frozen subsonic coordinate atlas.",
        ))

    classic_rows = read_csv(classic)
    classic_specs = [
        ("subsonic", "random shooting", "random", "independent_sub_random"),
        ("subsonic", "nearest anchor", "nearest_anchor", "independent_sub_nearest"),
        ("subsonic", "IDW", "idw", "independent_sub_idw"),
        ("supersonic", "random shooting", "random", "independent_sup_random"),
        ("supersonic", "nearest anchor", "nearest_anchor", "independent_sup_nearest"),
        ("supersonic", "IDW", "idw", "independent_sup_idw"),
    ]
    for regime, method, cfg, key in classic_specs:
        row = summary_row(classic, population="scoring_primary", regime=regime, method=cfg, configuration="ALL", threshold="strict")
        rows.append(make_row(
            f"INDEPENDENT_{regime.upper()}_{method.upper().replace(' ', '_')}", source=classic,
            regime=regime, campaign="KH_P2_CLASSIC_SCORING_V1", population="independent Sobol primary",
            configuration=cfg, method=method, result_column="joint", result_value=row["joint"], attempts=row["n"], denominator=row["n"],
            unique_coordinates=counts[key], filter_id=f"population=scoring_primary;method={row['method']};configuration=ALL",
            threshold=row["threshold"], scoring_script="documentation/complementary_scientific_validation/KH_P2_CLASSIC_SCORING_V1/score_p2_classic.py",
            caveats="SUP denominator is 999; ambiguous P2_SUP_0571 is not replaced." if regime == "supersonic" else "The subsonic nearest-anchor and IDW rows are deterministic one-realization comparisons on the 1,000-coordinate primary atlas.",
        ))

    for regime in ("subsonic", "supersonic"):
        for threshold in ("strict", "canonical", "permissive"):
            row = summary_row(p9, population="scoring_primary", regime=regime, configuration="ALL", chart="ALL", threshold=threshold)
            rows.append(make_row(
                f"P9_{regime.upper()}_{threshold.upper()}", source=p9, regime=regime,
                campaign="KH_P9_FINAL_SCORING_V1", population="P9 paired threshold sensitivity",
                configuration="ALL", method="paired physics-informed PINN versus data-only comparison", result_column="both/pinn_only/dataonly_only/neither",
                result_value=f"both={row['both']};pinn_only={row['pinn_only']};dataonly_only={row['dataonly_only']};neither={row['neither']}",
                attempts=row["n"], denominator=row["n"], unique_coordinates=row["distinct_coordinates"],
                filter_id=f"population=scoring_primary;chart=ALL;threshold={threshold}", threshold=threshold,
                scoring_script="documentation/complementary_scientific_validation/KH_P9_FINAL_SCORING_V1/score_p9.py",
                metric_version="P9 source-defined strict/canonical/permissive paired joint partition",
                alignment_and_mask="same routed P2 coordinates; common 241-point grid; native-reference-pressure mask; complex pressure alignment",
                units="paired profiles (count)",
                caveats="Counts are paired decisions for the same profiles, not independent samples or a causal estimate; all three source-defined thresholds are retained.",
            ))

    # Explicit frozen reference-atlas rows, separate from model/scoring aggregates.
    atlas_specs = [("subsonic", "SUB", 1000, 1000, 1000), ("supersonic", "SUP", 999, 988, 1000)]
    for regime, code, primary, conservative, n_rows in atlas_specs:
        rows.append(make_row(
            f"CANONICAL_{regime.upper()}_REFERENCE_ATLAS", source=reference, regime=regime,
            campaign="KH_P2_REFERENCE_RELEASE_V1", population="frozen classical reference atlas rows",
            configuration=f"{code}={n_rows} rows; primary={primary}; conservative={conservative}", method="classical reference atlas",
            result_column="scoring_primary", result_value=f"{primary}/{n_rows}", attempts=n_rows, denominator=n_rows,
            unique_coordinates=n_rows, filter_id=f"regime={code};REFERENCE_POINTWISE.csv scoring_primary",
            threshold="reference release primary mask", units="coordinates (count)", metric_version="reference-release primary/conservative masks",
            alignment_and_mask="frozen reference rows; SUP continuation and unresolved-root statuses retained",
            caveats="SUP contains 11 extended continuations and one unresolved multiple-root row; P2_SUP_0571 is not silently replaced.",
        ))

    outcomes = read_csv(historical_outcomes)
    for regime, method, suffix, unique in [
        ("Subsonic", "PINN-seeded", "PINN_SEEDED_SHOOTING", counts["historical_sub"]),
        ("Subsonic", "Random-seeded", "RANDOM_SHOOTING", counts["historical_sub"]),
        ("Supersonic", "PINN-seeded", "PINN_SEEDED_SHOOTING", counts["historical_sup"]),
        ("Supersonic", "Random-seeded", "RANDOM_SHOOTING", counts["historical_sup"]),
    ]:
        row = next(r for r in outcomes if r["regime"] == regime and r["method"] == method)
        rows.append(make_row(
            f"HISTORICAL_{regime.upper()}_{suffix}", source=historical_outcomes, regime=regime.lower(),
            campaign="T0_T1_T2_RESULTS_V1_20261215", population="historical shooting outcomes",
            configuration="ALL", method=method, result_column="joint_success", result_value=row["joint_success"],
            attempts=row["attempts"], denominator=row["attempts"], unique_coordinates=unique,
            filter_id=f"HISTORICAL_OUTCOMES.csv;regime={regime};method={method}", threshold="historical C1/S8 source-defined",
            output=(historical_sub if regime == "Subsonic" and method == "PINN-seeded" else
                    historical_random_sub if regime == "Subsonic" else historical_sup),
            metric_version="historical joint-success field; no rescoring",
            alignment_and_mask="historical source-defined masks and certification; repeated configurations share coordinates",
            units="successful attempts / attempts",
            caveats="These are archived outcome totals; they are descriptive and not independent coordinate populations.",
        ))

    timing_rows = read_csv(timing_stats)
    timing_specs = [
        ("T0_HISTORICAL_SUBSONIC_PINN_SPECTRAL", "Subsonic", "PINN-seeded", "spectral_solve", "Historical: all attempts", "ALL", 2000, "subsonic", "PINN-seeded historical spectral search"),
        ("T0_HISTORICAL_SUBSONIC_RANDOM_SPECTRAL", "Subsonic", "Random-seeded", "spectral_solve", "Historical: all attempts", "ALL", 2000, "subsonic", "Random-seeded historical spectral search"),
        ("T0_HISTORICAL_SUPERSONIC_PINN_SPECTRAL", "Supersonic", "PINN-seeded", "spectral_solve", "Historical: all attempts", "ALL", 2000, "supersonic", "PINN-seeded historical spectral search"),
        ("T0_HISTORICAL_SUPERSONIC_RANDOM_SPECTRAL", "Supersonic", "Random-seeded", "spectral_solve", "Historical: all attempts", "ALL", 2000, "supersonic", "Random-seeded historical spectral search"),
    ]
    for cid, regime_label, method, component, population, cfg, unique, regime, method_label in timing_specs:
        row = next(r for r in timing_rows if r["regime"] == regime_label and r["method"] == method and r["component"] == component and r["population"] == population and r["configuration"] == cfg)
        rows.append(make_row(
            cid, source=timing_stats, regime=regime, campaign="T0_T1_T2_RESULTS_V1_20261215",
            population=population.lower(), configuration=cfg, method=method_label, result_column="median_ms",
            result_value=row["median_ms"], attempts=row["n"], denominator=row["n"], unique_coordinates=unique,
            filter_id=f"TIMING_STATISTICS_MS.csv;regime={regime_label};method={method};component={component};configuration={cfg}",
            threshold="not applicable", run_or_receipt=timing_report, metric_version="archived timing summary; no rerun",
            alignment_and_mask="historical solver timing perimeter; failed searches retained; seed generation/modal/scoring excluded",
            units="milliseconds per attempt (median)", evidence_grade="archived_timing",
            caveats="Within-regime descriptive timing only; historical subsonic CPU identity is not proven and cross-regime hardware/grid contracts differ.",
        ))

    t1_unique = {reg: len({r["id"] for r in read_csv(t1_points) if r["regime"] == reg}) for reg in ("Subsonic", "Supersonic")}
    for cid, regime_label, regime, unique in [("T1_SUBSONIC_DIRECT_TIMING", "Subsonic", "subsonic", t1_unique["Subsonic"]), ("T1_SUPERSONIC_DIRECT_TIMING", "Supersonic", "supersonic", t1_unique["Supersonic"])]:
        row = next(r for r in timing_rows if r["regime"] == regime_label and r["method"] == "Direct PINN" and r["component"] == "total_s" and r["population"] == "T1: median of 7" and r["configuration"] == "ALL")
        rows.append(make_row(
            cid, source=timing_stats, regime=regime, campaign="T0_T1_T2_RESULTS_V1_20261215",
            population="T1 direct-inference pilot; median of seven repeats", configuration="ALL", method="direct PINN",
            result_column="median_ms", result_value=row["median_ms"], attempts=row["n"], denominator=row["n"], unique_coordinates=unique,
            filter_id=f"TIMING_STATISTICS_MS.csv;regime={regime_label};method=Direct PINN;component=total_s;configuration=ALL",
            threshold="not applicable", run_or_receipt="documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/CONSOLIDATED_RESULTS/VALIDATION.json",
            metric_version="T1 archived point-config median of seven repetitions",
            alignment_and_mask="preloaded models; routed direct inference; common 241-point grid; scoring and loading excluded",
            units="milliseconds per point-config pair (median)", evidence_grade="archived_timing",
            caveats="Pilot populations are deterministic and not representative censuses; the 576/192 rows are repeated point-config observations, not IID samples.",
        ))

    t2_unique = {
        "PINN-seeded": len({r["point_id"] for r in read_csv(t2_points) if r["method"] == "PINN_SEEDED"}),
        "Random-seeded": len({r["point_id"] for r in read_csv(t2_points) if r["method"] == "RANDOM"}),
    }
    for cid, method, unique in [("T2_SUBSONIC_PINN_FIXED_ROOT_TIMING", "PINN-seeded", t2_unique["PINN-seeded"]), ("T2_SUBSONIC_RANDOM_FIXED_ROOT_TIMING", "Random-seeded", t2_unique["Random-seeded"])]:
        row = next(r for r in timing_rows if r["regime"] == "Subsonic" and r["method"] == method and r["component"] == "total_s" and r["population"] == "T2: median of 7, certified roots" and r["configuration"] == "ALL")
        rows.append(make_row(
            cid, source=timing_stats, regime="subsonic", campaign="T0_T1_T2_RESULTS_V1_20261215",
            population="T2 subsonic fixed-root timing; certified roots", configuration="ALL", method=method,
            result_column="median_ms", result_value=row["median_ms"], attempts=row["n"], denominator=row["n"], unique_coordinates=unique,
            filter_id=f"TIMING_STATISTICS_MS.csv;regime=Subsonic;method={method};component=total_s;configuration=ALL",
            threshold="certified roots only", run_or_receipt="documentation/computational_benchmark/T0_T1_T2_RESULTS_V1_20261215/CONSOLIDATED_RESULTS/VALIDATION.json",
            metric_version="T2 fixed-root replay median of seven repetitions",
            alignment_and_mask="cached certified root; nominal+strict reconstruction, field interpolation and C1 checks; seed excluded",
            units="milliseconds per certified fixed-root reconstruction (median)", evidence_grade="archived_timing",
            caveats="This is a cached replay on the selected subsonic T2 population, not a full historical end-to-end timing census.",
        ))

    row = next(r for r in timing_rows if r["regime"] == "Supersonic" and r["method"] == "All" and r["component"] == "modal_seconds" and r["population"] == "Historical: evaluated modes" and r["configuration"] == "ALL")
    rows.append(make_row(
        "T2_SUPERSONIC_HISTORICAL_MODAL_RECONSTRUCTION", source=timing_stats, regime="supersonic",
        campaign="T0_T1_T2_RESULTS_V1_20261215", population="historical nearest-anchor evaluated modes",
        configuration="ALL", method="classical modal reconstruction", result_column="median_ms", result_value=row["median_ms"],
        attempts=row["n"], denominator=row["n"], unique_coordinates=counts["historical_sup"],
        filter_id="TIMING_STATISTICS_MS.csv;regime=Supersonic;method=All;component=modal_seconds;evaluated modes",
        threshold="converged/evaluated modes", run_or_receipt=timing_report, metric_version="archived historical modal timing; no rerun",
        alignment_and_mask="241-point fixed-root reconstruction; scoring excluded; modes without roots have no reconstruction duration",
        units="milliseconds per evaluated mode (historical single measurement)", evidence_grade="archived_timing",
        caveats="8,928 evaluated modes from 12,000 spectral attempts; this is not continuous end-to-end wall time and is not directly comparable to T2 subsonic replay.",
    ))

    robustness_payload = json.loads((ROOT / robustness).read_text(encoding="utf-8"))
    values = robustness_payload["new_seed_statistics"]["joint_pct"]["values"]
    rows.append(make_row(
        "ROBUSTNESS_SUP_SEED_VARIATION", source=robustness, regime="supersonic", campaign="KH_SUP_ATLAS17_ROBUSTNESS_FIX1_V1",
        population="two frozen independent seed evaluations; 2,000 coordinates each", configuration="SEED_2345+SEED_3456",
        method="checkpoint/seed robustness comparison", result_column="joint_pct", result_value=f"SEED_2345={values[0]}%;SEED_3456={values[1]}%",
        attempts=4000, denominator=4000, unique_coordinates=2000, filter_id="ROBUSTNESS_REPORT.json;new_seed_statistics.joint_pct",
        threshold="source-defined FIX1 joint criterion", metric_version="robustness report joint percentage; no rescoring",
        alignment_and_mask="fixed protocol and reference atlas; no checkpoint reselection", units="percent joint success",
        caveats="Two seed evaluations share the same 2,000-coordinate atlas; this is a robustness result, not a statistical independence claim.",
    ))

    ablation_rows = read_csv(ablation)
    transitions = Counter(r["transition"] for r in ablation_rows)
    rows.append(make_row(
        "ABLATION_SUP_TARGETED_135", source=ablation, regime="supersonic", campaign="TARGETED_ABLATIONS",
        population="135 frozen targeted ablation comparisons", configuration="P01_SPEC+P01_SPEC_PSCALED+P02_SPEC+P04_SPEC",
        method="targeted spectral-loss ablation", result_column="transition", result_value=";".join(f"{k}={v}" for k, v in sorted(transitions.items())),
        attempts=len(ablation_rows), denominator=len(ablation_rows), unique_coordinates=len({r["target_id"] for r in ablation_rows}),
        filter_id="POINTWISE_COMPARISON_135.csv;all rows", threshold="source-defined S5/S8 criteria",
        metric_version="archived old/new category transitions; no rerun", alignment_and_mask="frozen targeted coordinates and archived old/new metrics",
        units="targeted profiles (count)", caveats="Ablation transitions are protocol-specific and do not establish a global ranking of architectures.",
    ))

    rows.append(make_row(
        "HISTORICAL_NEAREST_IDW_SOURCE_GAP", source=classic_readme, regime="subsonic+supersonic",
        campaign="KH_P2_CLASSIC_SCORING_V1", population="historical-specific method comparison", configuration="nearest_anchor;IDW",
        method="nearest-anchor; IDW", result_column="historical_specific_evidence", result_value="not established",
        attempts="", denominator="", unique_coordinates="", filter_id="README scope statement", threshold="not applicable",
        evidence_grade="documentary_gap", verification_level="EVIDENCE_PRESENT;HASH_VERIFIED;UNRESOLVED_LIMITATION",
        caveats="The frozen CLASSIC release is explicitly an independent Sobol scoring table. No historical nearest-anchor/IDW pointwise release was established; the independent rows above must not be relabeled historical.",
        status="UNRESOLVED_SOURCE_NOT_ESTABLISHED", metric_version="not applicable", alignment_and_mask="not applicable", units="not applicable",
    ))

    p11_source = "documentation/complementary_scientific_validation/KH_P11_CLOSEOUT_V2/REPORT.json"
    rows.append(make_row(
        "P11_SUP_CLASSICAL_COST_COVERAGE", source=p11_source, regime="supersonic", campaign="KH_P11_CLOSEOUT_V2", population="offline exact-mode-hash attribution ledger",
        configuration="246 unique modal hashes", method="historical classical-cost attribution by exact mode SHA",
        result_column="sup_classical_hash_matched_profiles", result_value="87/246", attempts=87, denominator=246,
        unique_coordinates=246, filter_id="REPORT.json field sup_classical_hash_matched_profiles", threshold="not applicable",
        output="documentation/complementary_scientific_validation/KH_P11_CLOSEOUT_V2/SUP_CLASSICAL_HASH_MATCHED_JOBS.csv",
        run_or_receipt="documentation/complementary_scientific_validation/KH_P11_CLOSEOUT_V2/README.md",
        evidence_grade="partial_offline_ledger", metric_version="exact mode-SHA attribution in closeout ledger",
        alignment_and_mask="not applicable; ledger attribution rather than a coordinate score", units="profiles (count); allocation hours are not utilization",
        caveats="87/246 profiles have matched successful generation logs; 159 remain unattributed. This is partial historical cost coverage, not full construction cost or a speedup claim.",
        status="PARTIAL_VERIFIED_COST_COVERAGE",
    ))
    rows.append(make_row(
        "P1_P2_LOSS_AND_MODEL_AUDIT", source="subsonic/evaluation/validation/provenance/ARTICLE_P1_P2_VERIFIED_RESULTS.csv",
        regime="subsonic", campaign="ARTICLE_P1_P2_VERIFIED_RESULTS", population="retained P1/P2 models",
        configuration="P1/P2 seeds and physics_only/hybrid protocols", method="PINN loss/model ablation audit",
        result_column="metric/value rows", attempts="documented in source", denominator="documented in source",
        unique_coordinates="documented in source", filter_id="verification_status=CONFIRMED", threshold="source-defined",
        metric_version="source-defined audit metrics", alignment_and_mask="source-defined model/evaluation masks", units="source-defined metrics",
        caveats="This indexes archived evidence; it does not reinterpret loss semantics or rerun training.",
    ))
    rows.append(make_row(
        "REFERENCE_BRANCH_IDENTITY", source="documentation/complementary_scientific_validation/KH_P2_REFERENCE_RELEASE_V1/RELEASE.json",
        regime="subsonic+supersonic", campaign="KH_P2_REFERENCE_RELEASE_V1",
        population="combined frozen reference release (SUB=1000; SUP=1000 rows; primary=1999; conservative=1988)",
        configuration="SUB=1000;SUP=1000; primary=1999; conservative=1988", method="classical reference selection",
        result_column="global_branch_identity_proven", result_value="false", attempts=2000, denominator=2000,
        unique_coordinates=2000, filter_id="RELEASE.json counts and primary/conservative masks", threshold="not applicable",
        metric_version="reference-release branch-identity status", alignment_and_mask="combined SUB/SUP frozen release; no global branch proof",
        units="coordinates (count); boolean status", caveats="The release explicitly states global branch identity is not proven; P2_SUP_0571 remains unresolved. The combined counts must not be presented as supersonic-only.",
        evidence_grade="archived_release", verification_level="EVIDENCE_PRESENT;HASH_VERIFIED;UNRESOLVED_LIMITATION", status="UNRESOLVED_BRANCH_IDENTITY",
    ))

    if len({r["claim_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate claim_id in generated register")
    for row in rows:
        if not row["source_sha256"]:
            raise ValueError(f"Missing source hash for {row['claim_id']}: {row['source_path']}")

    with (OUT / "CLAIM_EVIDENCE_REGISTER.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    payload = {"schema_version": "1.1", "row_count": len(rows), "fields": FIELDS, "rows": rows}
    (OUT / "CLAIM_EVIDENCE_REGISTER.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"row_count": len(rows), "output": "documentation/publication/CLAIM_EVIDENCE_REGISTER.csv", "population_counts": counts}, indent=2))


if __name__ == "__main__":
    main()
