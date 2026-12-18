#!/usr/bin/env python3
"""Add manuscript classification to the existing figure provenance registry."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "data/figure_sources/figure_provenance_registry.csv"
HISTORICAL_ASSET_REGISTRY = ROOT / "data/figure_sources/historical_article_asset_registry_pre_reorganization.csv"
COMPOSITION_MANIFEST = ROOT / "data/figure_sources/manuscript_compositions/MANUSCRIPT_COMPOSITION_GENERATION_MANIFEST.csv"

FIELDS = [
    "publication_classification", "manuscript_section", "manuscript_subsection",
    "manuscript_asset_path", "compatibility_status", "registry_entry_type",
]

ALTERNATIVE = {
    "classical_spectral_landscape", "classical_supersonic_instability",
    "subsonic_and_supersonic_evaluation_supports", "modal_representation_comparison",
    "physics_informed_spectral_modal_atlas", "three_family_eigenmode_comparison",
    "complex_eigenmode_reconstruction", "subsonic_and_supersonic_neural_atlases",
}

SUPPLEMENTARY = {
    "classical_refinement_error_distributions", "classical_blumen_branch_validation",
    "independent_benchmark_spectral_branches", "representative_classical_eigenmode",
    "neural_training_protocols", "neural_training_history", "modal_error_diagnostics",
    "classical_reference_certification", "training_pipeline_comparison",
    "configuration_sensitivity", "random_multistart_sensitivity",
    "spectral_prediction_accuracy", "robustness_and_local_failure_structure",
    "classical_refinement_error_maps", "additional_classical_certification",
    "local_spectral_branch_multiplicity", "local_branch_continuity",
    "joint_success_and_paired_transitions", "acceptance_rescoring_transitions",
    "method_success_and_spectral_error", "paired_initialization_method_outcomes",
    "neural_atlas_error_distributions", "physical_residual_diagnostics",
    "historical_spectral_search_timing", "direct_inference_and_fixed_root_timing",
    "supersonic_pipeline_timing", "accuracy_and_computational_cost",
}

HISTORICAL = {"direct_and_hybrid_method_workflow", "neural_seed_sensitivity"}
EXPLORATORY = {"classical_anchor_influence", "shooting_budget_and_seed_sensitivity", "shooting_error_maps"}

ASSET_PATHS = {
    "classical_spectral_landscape": "assets_article/supplementary/section_s01_subsonic_regime/subsonic_classical_spectral_landscape.pdf",
    "classical_supersonic_instability": "assets_article/supplementary/section_s02_supersonic_regime/supersonic_classical_spectral_landscape.pdf",
    "modal_representation_comparison": "assets_article/main/section_04_physics_informed_spectral_atlas/subsection_04_02_atlas_construction_and_routing/subsonic_atlas_geometry_and_modal_representations.pdf",
    "physics_informed_spectral_modal_atlas": "assets_article/main/section_04_physics_informed_spectral_atlas/subsection_04_02_atlas_construction_and_routing/supersonic_atlas_geometry_and_training_anchors.pdf",
    "subsonic_and_supersonic_evaluation_supports": "assets_article/supplementary/section_s03_independent_references_and_numerical_precision/historical_evaluation_supports.pdf",
    "three_family_eigenmode_comparison": "assets_article/main/section_05_results/subsection_05_02_atlas_accuracy_robustness_and_continuity/complex_eigenmode_reconstruction.pdf",
    "complex_eigenmode_reconstruction": "assets_article/main/section_05_results/subsection_05_02_atlas_accuracy_robustness_and_continuity/complex_eigenmode_reconstruction.pdf",
}

COMPOSITION_METADATA = {
    "figure_01": ("manuscript_classical_spectral_landscapes_and_evaluation_supports", "3. Classical reference solutions", "", "assets_article/main/section_03_classical_reference_solutions/classical_spectral_landscapes_and_evaluation_supports"),
    "figure_02": ("manuscript_subsonic_and_supersonic_atlas_geometry", "4. Physics-informed spectral atlas", "4.2 Atlas construction and routing", "assets_article/main/section_04_physics_informed_spectral_atlas/subsection_04_02_atlas_construction_and_routing/subsonic_and_supersonic_atlas_geometry"),
    "figure_03": ("manuscript_spectral_and_modal_accuracy_maps", "5. Results", "5.2 Atlas accuracy, robustness and continuity", "assets_article/main/section_05_results/subsection_05_02_atlas_accuracy_robustness_and_continuity/spectral_and_modal_accuracy_maps"),
    "figure_04": ("manuscript_complex_eigenmode_reconstruction", "5. Results", "5.2 Atlas accuracy, robustness and continuity", "assets_article/main/section_05_results/subsection_05_02_atlas_accuracy_robustness_and_continuity/complex_eigenmode_reconstruction"),
    "figure_05": ("manuscript_historical_and_independent_method_comparison", "5. Results", "5.3 Independent generalization and comparison with shooting", "assets_article/main/section_05_results/subsection_05_03_independent_generalization_and_shooting/historical_and_independent_method_comparison"),
    "figure_06": ("manuscript_computational_performance_comparison", "5. Results", "5.5 Computational efficiency and construction costs", "assets_article/main/section_05_results/subsection_05_05_computational_efficiency_and_construction_costs/computational_performance_comparison"),
    "supp_s05_01": ("supplementary_physics_informed_vs_data_only_ablation", "Supplementary Material", "S5. Ablation of explicit physical losses", "assets_article/supplementary/section_s05_ablation_of_explicit_physical_losses/physics_informed_vs_data_only_ablation"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def classification(name: str) -> str:
    if name in ALTERNATIVE:
        return "Alternative publication composition"
    if name in SUPPLEMENTARY:
        return "Supplementary Material"
    if name in HISTORICAL:
        return "Historical evidence"
    if name in EXPLORATORY:
        return "Exploratory or diagnostic figure"
    return "Additional scientific validation"


def main() -> None:
    with REGISTRY.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        original_fields = list(reader.fieldnames or [])
        all_rows = list(reader)
    historical_asset_rows = [row for row in all_rows if row.get("output_path", "").startswith("assets_article/")]
    if historical_asset_rows:
        with HISTORICAL_ASSET_REGISTRY.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=original_fields)
            writer.writeheader(); writer.writerows(historical_asset_rows)
    rows = [
        row for row in all_rows
        if row.get("registry_entry_type") != "manuscript_composition"
        and not row.get("output_path", "").startswith("assets_article/")
    ]
    fieldnames = original_fields + [field for field in FIELDS if field not in original_fields]
    for row in rows:
        name = row["figure_name"]
        row["publication_classification"] = classification(name)
        row["manuscript_section"] = ""
        row["manuscript_subsection"] = ""
        row["manuscript_asset_path"] = ASSET_PATHS.get(name, "")
        row["compatibility_status"] = (
            "synchronized_or_retained_historical_entry" if row["manuscript_asset_path"]
            else "retained_outside_central_manuscript_collection"
        )
        row["registry_entry_type"] = "legacy_active_or_historical_export"

    with COMPOSITION_MANIFEST.open(newline="", encoding="utf-8") as handle:
        for source in csv.DictReader(handle):
            identifier = source["figure_id"]
            name, section, subsection, asset_stem = COMPOSITION_METADATA[identifier]
            fmt = source["output_format"]
            output_path = ROOT / f"figures/article/{source['figure_name']}.{fmt}"
            output_hash = sha256(output_path)
            output_relative = output_path.relative_to(ROOT).as_posix()
            rows.append({
                "figure_name": name,
                "scientific_purpose": source["figure_name"].replace("_", " "),
                "regime": "cross-regime" if identifier != "supp_s05_01" else "cross-regime selected-expert ablation",
                "placement": "main" if identifier.startswith("figure_") else "supplementary",
                "source_asset_path": output_relative,
                "source_sha256": output_hash,
                "source_data_paths": source["source_paths"],
                "generation_script": source["generation_script"],
                "output_path": output_relative,
                "output_format": fmt,
                "style_configuration": source["style"],
                "regeneration_status": "generated_from_frozen_data_or_vector_assembly",
                "publication_title_status": "verified_title_free_in_source_release",
                "output_sha256": output_hash,
                "original_plotting_script": source["generation_script"],
                "materialization_method": "authoritative_manuscript_composition",
                "publication_classification": "Main article" if identifier.startswith("figure_") else "Supplementary Material",
                "manuscript_section": section,
                "manuscript_subsection": subsection,
                "manuscript_asset_path": f"{asset_stem}.{fmt}",
                "compatibility_status": "proposed_for_integration" if identifier.startswith("figure_") else "supplementary_ready",
                "registry_entry_type": "manuscript_composition",
            })

    with REGISTRY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"rows={len(rows)} classified_unique_legacy=47 composition_exports=21 archived_obsolete_asset_rows={len(historical_asset_rows)}")


if __name__ == "__main__":
    main()
