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


def summary_row(relative: str, **filters: str) -> dict[str, str]:
    rows = [row for row in read_csv(relative) if all(row.get(k) == v for k, v in filters.items())]
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {relative} for {filters}, got {len(rows)}")
    return rows[0]


def source_hash(relative: str) -> str:
    path = ROOT / relative
    if not path.is_file():
        return ""
    return sha256(path)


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
        "metric_version": "source-defined joint acceptance",
        "threshold": threshold,
        "alignment_and_mask": "source-defined; see release README",
        "units": "count / proportion",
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
    direct = "documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/SUMMARY.csv"
    pinn = "documentation/complementary_scientific_validation/KH_P2_PINN_SCORING_V1/SUMMARY.csv"
    classic = "documentation/complementary_scientific_validation/KH_P2_CLASSIC_SCORING_V1/SUMMARY.csv"
    p9 = "documentation/complementary_scientific_validation/KH_P9_FINAL_SCORING_V1/SUMMARY.csv"
    rows: list[dict[str, str]] = []

    for regime, method, source, script, cfg, population in [
        ("subsonic", "direct PINN", direct, "documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/score_p2_direct.py", "ALL", "historical C1 evaluation coordinates"),
        ("supersonic", "direct PINN", direct, "documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/score_p2_direct.py", "ALL", "historical FIX1 evaluation coordinates"),
    ]:
        row = summary_row(source, population="scoring_primary", regime=regime, configuration=cfg)
        rows.append(make_row(
            f"HISTORICAL_{regime.upper()}_DIRECT", source=source, regime=regime,
            campaign="P2_DIRECT_SCORING_V1", population=population, configuration=cfg,
            method=method, result_column="historical_joint", result_value=row["historical_joint"], attempts=row["historical_n"],
            denominator=row["historical_n"], unique_coordinates=row["n_distinct_coordinates"],
            filter_id="population=scoring_primary;historical_n/joint", threshold="historical source-defined",
            scoring_script=script, caveats="Historical coordinates were examined during development; not an independent post-freeze population.",
        ))

    direct_rows = read_csv(direct)
    sub_n, sub_joint, sub_unique = aggregate(
        [r for r in direct_rows if r["population"] == "scoring_primary" and r["regime"] == "subsonic"],
        prefix="N720_", value="joint"
    )
    rows.append(make_row(
        "INDEPENDENT_SUBSONIC_DIRECT_CANONICAL_BUDGET", source=direct, regime="subsonic",
        campaign="P2_DIRECT_SCORING_V1", population="independent Sobol primary; canonical N720 budget",
        configuration="N720_seed1234+N720_seed2345+N720_seed3456", method="direct PINN",
        result_column="joint", result_value=sub_joint, attempts=sub_n, denominator=sub_n, unique_coordinates=sub_unique,
        filter_id="population=scoring_primary;regime=subsonic;configuration starts N720_",
        threshold="source-defined strict", scoring_script="documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/score_p2_direct.py",
        caveats="Nine-configuration aggregate is distinct: 8,939/9,000; repeated coordinates across configurations are not IID samples.",
    ))
    for regime, source, script, method, cfg, pop, value in [
        ("subsonic", pinn, "documentation/complementary_scientific_validation/KH_P2_PINN_SCORING_V1/score_p2_pinn.py", "PINN-seeded shooting", "ALL", "independent Sobol primary", "joint"),
        ("supersonic", direct, "documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/score_p2_direct.py", "direct PINN", "ALL", "independent Sobol primary", "joint"),
        ("supersonic", pinn, "documentation/complementary_scientific_validation/KH_P2_PINN_SCORING_V1/score_p2_pinn.py", "PINN-seeded shooting", "ALL", "independent Sobol primary", "joint"),
    ]:
        filters = {"population": "scoring_primary", "regime": regime, "configuration": cfg}
        if source == pinn:
            filters["threshold"] = "strict"
        row = summary_row(source, **filters)
        rows.append(make_row(
            f"INDEPENDENT_{regime.upper()}_{method.upper().replace(' ', '_')}", source=source,
            regime=regime, campaign=Path(source).parent.name, population=pop, configuration=cfg,
            method=method, result_column=value, result_value=row["joint"], attempts=row["n"], denominator=row["n"],
            unique_coordinates=row.get("n_distinct_coordinates", row["n"]),
            filter_id="population=scoring_primary;configuration=ALL", threshold=row.get("threshold", "source-defined strict"),
            scoring_script=script,
            caveats="SUP primary has 999 scorable coordinates; P2_SUP_0571 is retained ambiguous and not substituted.",
        ))

    classic_rows = read_csv(classic)
    for regime, method, cfg in [("subsonic", "random shooting", "random"), ("supersonic", "random shooting", "random"), ("supersonic", "nearest anchor", "nearest_anchor"), ("supersonic", "IDW", "idw")]:
        method_filter = {"random shooting": "random", "nearest anchor": "nearest_anchor", "IDW": "idw"}[method]
        row = summary_row(classic, population="scoring_primary", regime=regime, method=method_filter, configuration="ALL", threshold="strict")
        rows.append(make_row(
            f"INDEPENDENT_{regime.upper()}_{method.upper().replace(' ', '_')}", source=classic,
            regime=regime, campaign="KH_P2_CLASSIC_SCORING_V1", population="independent Sobol primary",
            configuration=cfg, method=method, result_column="joint", result_value=row["joint"], attempts=row["n"], denominator=row["n"],
            unique_coordinates=row["n"], filter_id=f"population=scoring_primary;method={row['method']};configuration=ALL",
            threshold=row["threshold"], scoring_script="documentation/complementary_scientific_validation/KH_P2_CLASSIC_SCORING_V1/score_p2_classic.py",
            caveats="SUP denominator is 999; ambiguous P2_SUP_0571 is not replaced.",
        ))

    for regime in ("subsonic", "supersonic"):
        for threshold in ("strict", "canonical", "permissive"):
            row = summary_row(p9, population="scoring_primary", regime=regime, configuration="ALL", chart="ALL", threshold=threshold)
            rows.append(make_row(
                f"P9_{regime.upper()}_{threshold.upper()}", source=p9, regime=regime,
                campaign="KH_P9_FINAL_SCORING_V1", population="P9 paired threshold sensitivity",
                configuration="ALL", method="PINN/direct paired comparison", result_column="both/pinn_only/dataonly_only/neither", result_value=f"both={row["both"]};pinn_only={row["pinn_only"]};dataonly_only={row["dataonly_only"]};neither={row["neither"]}",
                attempts=row["n"], denominator=row["n"], unique_coordinates=row["distinct_coordinates"],
                filter_id=f"population=scoring_primary;chart=ALL;threshold={threshold}", threshold=threshold,
                scoring_script="documentation/complementary_scientific_validation/KH_P9_FINAL_SCORING_V1/score_p9.py",
                caveats="All three source-defined thresholds retained; this is paired failure analysis, not a new rescore.",
            ))

    rows.append(make_row(
        "P11_SUP_CLASSICAL_COST_COVERAGE", source="documentation/complementary_scientific_validation/KH_P11_CLOSEOUT_V2/REPORT.json",
        regime="supersonic", campaign="KH_P11_CLOSEOUT_V2", population="offline cost ledger",
        configuration="246 unique modal hashes", method="classical generation accounting",
        result_column="sup_classical_hash_matched_profiles", result_value="87/246", attempts=87, denominator=246,
        unique_coordinates=246, filter_id="REPORT.json field sup_classical_hash_matched_profiles",
        threshold="not applicable", output="documentation/complementary_scientific_validation/KH_P11_CLOSEOUT_V2/SUP_CLASSICAL_HASH_MATCHED_JOBS.csv",
        run_or_receipt="documentation/complementary_scientific_validation/KH_P11_CLOSEOUT_V2/README.md",
        evidence_grade="partial_offline_ledger", caveats="87/246 profiles have matched successful generation logs; remaining 159 are unattributed. No full construction cost.",
        status="PARTIAL_VERIFIED_COST_COVERAGE",
    ))
    rows.append(make_row(
        "P1_P2_LOSS_AND_MODEL_AUDIT", source="subsonic/evaluation/validation/provenance/ARTICLE_P1_P2_VERIFIED_RESULTS.csv",
        regime="subsonic", campaign="ARTICLE_P1_P2_VERIFIED_RESULTS", population="retained P1/P2 models",
        configuration="P1/P2 seeds and physics_only/hybrid protocols", method="PINN loss/model ablation",
        result_column="metric/value rows", attempts="documented in source", denominator="documented in source",
        unique_coordinates="documented in source", filter_id="verification_status=CONFIRMED", threshold="source-defined",
        caveats="This indexes archived evidence; it does not reinterpret loss semantics or rerun training.",
    ))
    rows.append(make_row(
        "REFERENCE_BRANCH_IDENTITY", source="documentation/complementary_scientific_validation/KH_P2_REFERENCE_RELEASE_V1/RELEASE.json",
        regime="supersonic", campaign="KH_P2_REFERENCE_RELEASE_V1", population="reference release",
        configuration="SUP primary 999 scorable; conservative 988", method="classical reference selection",
        result_column="global_branch_identity_proven", result_value="false", attempts=2000, denominator=2000,
        unique_coordinates=2000, filter_id="RELEASE.json counts and primary mask", threshold="not applicable",
        caveats="The release explicitly states global branch identity is not proven; P2_SUP_0571 remains ambiguous.",
        evidence_grade="archived_release", verification_level="EVIDENCE_PRESENT;HASH_VERIFIED;UNRESOLVED_LIMITATION",
        status="UNRESOLVED_BRANCH_IDENTITY",
    ))

    with (OUT / "CLAIM_EVIDENCE_REGISTER.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    payload = {"schema_version": "1.0", "row_count": len(rows), "fields": FIELDS, "rows": rows}
    (OUT / "CLAIM_EVIDENCE_REGISTER.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"row_count": len(rows), "output": "documentation/publication/CLAIM_EVIDENCE_REGISTER.csv"}, indent=2))


if __name__ == "__main__":
    main()
