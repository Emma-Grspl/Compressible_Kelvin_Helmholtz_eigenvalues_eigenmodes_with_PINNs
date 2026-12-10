#!/usr/bin/env python3
"""Update the stable asset catalogue after final scientific/showcase generation."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "assets/full/ASSET_CATALOG.csv"

UPDATES = {
    "P0-04": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py"),
    "P0-05": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_corrected_p0_p4_figures.py", method="Direct R0-R1 and R1-R2 ECDFs; exact spectral zeros retained as CDF mass at zero."),
    "P1-01": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", exact_sources="results/p1/fixed_M_alpha_snapshot/frozen_campaign/analysis/P1_FROZEN_2026-09-24_trajectory.csv;results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv", method="Selected-checkpoint eigenvalues and signed-free absolute-error comparison to the closest recorded trajectory point."),
    "P1-02": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py"),
    "P1-03": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", canonical_path="figures/supplementary/p1_physics_diagnostics", exact_sources="results/p1/fixed_M_alpha_snapshot/frozen_campaign/analysis/p1_eigenpair_audit_10k_all_seeds.csv", method="Frozen epoch-10,000 PDE, matching and overlap diagnostics by seed.", limitations="Diagnostics are the archived audit values; no checkpoint replay was performed."),
    "P1-04": dict(status="NEEDS_REVIEW", limitations="Historical normalized V2 reconstruction source and archived aligned profile arrays are absent locally; no substitute profile was fabricated."),
    "P2-03": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py"),
    "P2-04": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py"),
    "P2-05": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", exact_sources="results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_paired_summary.csv", method="Paired physics-only to hybrid error change for each seed."),
    "P2-06": dict(status="NEEDS_REVIEW", limitations="Historical normalized V2 reconstruction source and archived aligned P2 profile arrays are absent locally; canary architecture is not a scientific substitute."),
    "P3-04": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", exact_sources="data/p3/atlas_metadata/EXPERT_SUMMARY_50.tsv;ATLAS.json", method="Exact expert-domain rectangles and checkpoint-selection distribution; deterministic runtime routing documented."),
    "P3-05": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", canonical_path="tables/csv/p3_expert_catalog_50"),
    "P3-06": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", method="ECDF by frozen historical joint-success status; no thresholds recomputed."),
    "P3-07": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", canonical_path="tables/csv/p3_joint_failures_16"),
    "P3-08": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", exact_sources="results/p3/c50_all17_campaigns/C50_N720_ANCHOR_BUDGET_ABLATION_V1/POSTTRAIN_AUDIT_V1_20261105/SCIENTIFIC_EVIDENCE_V1/METRIC_SUMMARIES.csv", method="Frozen post-training medians, p95 envelopes and metric-specific failure counts for N600-N850."),
    "P4-03": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", exact_sources="P4_POINTWISE_SPECTRAL_ERROR_BOUNDS_42000.csv;final_evaluation/SEALED_RESULTS.csv", method="Fixed 16x16 Mach-eta bins joined by test_id; median nominal spectral error, no interpolation."),
    "P4-04": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_corrected_p0_p4_figures.py", method="Percentage-stacked initial success and frozen-rescoring promotions with exact counts."),
    "P4-05": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", method="18,000 one-to-one pairs keyed by budget, seed and test_id."),
    "P4-06": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", canonical_path="tables/csv/p4_rescoring_transitions_21", output_formats="CSV;LaTeX", method="Original/final pass and fail counts from the 21 frozen configuration rows."),
    "P4-08": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_final_scientific_assets.py", method="Budget and seed curves for budgeted methods; random shooting shown only in the method-level promotion panel because it has no anchor budget."),
    "SHOW-01": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_showcase_assets.py", canonical_path="assets/showcase/summary_diagrams/p3_atlas_routing_explainer"),
    "SHOW-02": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_showcase_assets.py", asset_name="Résumé visuel des résultats validés", canonical_path="assets/showcase/summary_diagrams/validated_results_summary", exact_sources="P1 frozen trajectory;P2_FINAL_paired_summary.csv;P3 SEALED_RESULTS.csv;P4 frozen configuration audit", method="Four source-backed result cards with an explicit no-new-campaign disclaimer."),
    "SHOW-03": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_showcase_assets.py", asset_name="Bannière du dépôt", canonical_path="assets/showcase/summary_diagrams/repository_banner", method="P0-P4 progression and validated counts only."),
    "SHOW-04": dict(status="GENERATED", generator_script="scripts/generate_figures/generate_showcase_assets.py"),
}


def main() -> None:
    with CATALOG.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle); rows = list(reader); fields = reader.fieldnames
    assert fields is not None
    for row in rows:
        if row["asset_id"] in UPDATES:
            row.update(UPDATES[row["asset_id"]])
    rows.extend([
        {
            "asset_id":"P1-06","scientific_part":"P1","asset_name":"Historiques d'entraînement P1","asset_type":"training-curve","scope":"supplementary",
            "scientific_objective":"Documenter la convergence des cinq runs physics-only.","question_answered":"Comment pertes, valeur propre et audit modal évoluent-ils sur 20 000 epochs ?",
            "exact_sources":"results/p1/fixed_M_alpha_snapshot/frozen_campaign/runs_20k/seed_*/history.csv","method":"Courbes enregistrées, sous-échantillonnées uniquement pour le rendu ; 20 000 lignes vérifiées par seed.",
            "generator_script":"scripts/generate_figures/generate_final_scientific_assets.py","output_formats":"PDF;SVG;PNG","canonical_path":"figures/supplementary/p1_training_history","status":"GENERATED",
            "reproducibility_link":"reproducibility/REPRODUCIBILITY_MATRIX.csv","limitations":"Les historiques décrivent les runs archivés et ne constituent pas une nouvelle optimisation.","old_article_analogue":"Table S3.4",
        },
        {
            "asset_id":"SHOW-05","scientific_part":"P0-P4","asset_name":"Aperçu scientifique README","asset_type":"preview-mosaic","scope":"showcase",
            "scientific_objective":"Présenter les figures principales dans un aperçu GitHub compact.","question_answered":"Quels visuels résument le workflow et les résultats validés ?",
            "exact_sources":"figures/main/training_schematics_p1_p2_p3.png;figures/main/p1_seed_sensitivity.png;figures/main/p3_atlas_coverage_and_test_errors.png;figures/main/p4_method_success_and_spectral_error.png","method":"Mosaïque sans transformation des données scientifiques.",
            "generator_script":"scripts/generate_figures/generate_showcase_assets.py","output_formats":"SVG;PNG","canonical_path":"assets/showcase/previews/readme_scientific_overview","status":"GENERATED",
            "reproducibility_link":"reproducibility/REPRODUCIBILITY_MATRIX.csv","limitations":"Aperçu éditorial ; utiliser les figures sources pour l'analyse quantitative.","old_article_analogue":"Figures 3;4;6;8",
        },
    ])
    ids=[r["asset_id"] for r in rows]
    assert len(ids)==len(set(ids))==50
    with CATALOG.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    counts={status:sum(r["status"]==status for r in rows) for status in sorted({r["status"] for r in rows})}
    print({"rows":len(rows),"status_counts":counts})


if __name__=="__main__":main()
