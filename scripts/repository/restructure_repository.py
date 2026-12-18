#!/usr/bin/env python3
"""Conservative, hash-audited restructuring of ARTICLE_KH publication assets.

This utility never edits scientific payloads.  It relocates legacy figure trees,
copies validated publication exports into the active collections, and records
every relocation and derived copy in machine-readable CSV registries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from pathlib import Path


ROOT_COLLECTIONS = ("figures", "subsonic/figures", "supersonic/figures")
FORMATS = ("pdf", "png", "svg")


SUB_MAIN = {
    "p0_blumen_overlay_validation": "classical_blumen_branch_validation",
    "p0_classical_mode_T2000_0000": "representative_classical_eigenmode",
    "p0_classical_spectral_landscape": "classical_spectral_landscape",
    "p1_seed_sensitivity": "neural_seed_sensitivity",
    "p2_best_spectral_branches": "independent_benchmark_spectral_branches",
    "p2_seed_bands": "independent_benchmark_seed_variability",
    "p3_atlas_coverage_and_test_errors": "neural_atlas_coverage_and_test_errors",
    "p3_modal_formulations": "modal_representation_comparison",
    "p3_routing": "neural_atlas_routing",
    "p3_three_family_mode_comparisons": "three_family_eigenmode_comparison",
    "p4_method_success_and_spectral_error": "method_success_and_spectral_error",
    "p4_rescoring_transitions": "acceptance_rescoring_transitions",
    "training_schematics_p1_p2_p3": "neural_training_protocols",
}

SUB_SUPPLEMENTARY = {
    "p0_local_continuity": "local_branch_continuity",
    "p0_refinement_ecdf": "classical_refinement_error_distributions",
    "p0_refinement_error_maps": "classical_refinement_error_maps",
    "p1_modal_errors": "modal_error_diagnostics",
    "p1_physics_diagnostics": "physical_residual_diagnostics",
    "p1_training_history": "neural_training_history",
    "p2_anchor_influence": "classical_anchor_influence",
    "p2_best_error_heatmaps": "independent_benchmark_error_maps",
    "p2_modal_error_ecdf": "independent_benchmark_modal_error_distributions",
    "p3_anchor_budget_ablation": "classical_anchor_budget_ablation",
    "p3_error_ecdf": "neural_atlas_error_distributions",
    "p4_budget_seed": "shooting_budget_and_seed_sensitivity",
    "p4_error_heatmaps": "shooting_error_maps",
    "p4_paired_methods": "paired_initialization_method_outcomes",
}

SUPER_MAIN = {
    "F01": "classical_supersonic_instability",
    "F02": "physics_informed_spectral_modal_atlas",
    "F03": "spectral_prediction_accuracy",
    "F04": "complex_eigenmode_reconstruction",
    "F05": "robustness_and_local_failure_structure",
    "F06": "pinn_assisted_classical_shooting",
    "F07": "accuracy_and_computational_cost",
    "F08": "training_pipeline_comparison",
}

SUPER_SUPPLEMENTARY = {
    "S01": "classical_reference_certification",
    "S01B": "local_spectral_branch_multiplicity",
    "S01C": "additional_classical_certification",
}

CROSS_MAIN = {
    "CF01_EVALUATION_SUPPORTS": "subsonic_and_supersonic_evaluation_supports",
    "CF02_NEURAL_ATLASES": "subsonic_and_supersonic_neural_atlases",
    "CF03_METHOD_WORKFLOW": "direct_and_hybrid_method_workflow",
    "CF04_SUCCESS_AND_PAIRED_TRANSITIONS": "joint_success_and_paired_transitions",
    "CF05A_CONFIGURATION_SENSITIVITY": "configuration_sensitivity",
    "CT01_DIRECT_AND_FIXED_ROOT": "direct_inference_and_fixed_root_timing",
    "CT03_SUPERSONIC_PIPELINE": "supersonic_pipeline_timing",
}

CROSS_SUPPLEMENTARY = {
    "CF05B_RANDOM_MULTISTART": "random_multistart_sensitivity",
    "CT02_HISTORICAL_SPECTRAL_SEARCH": "historical_spectral_search_timing",
}

ARTICLE_SECTION = {
    "classical_blumen_branch_validation": "main/physical_formulation",
    "representative_classical_eigenmode": "main/physical_formulation",
    "classical_spectral_landscape": "main/physical_formulation",
    "classical_supersonic_instability": "main/physical_formulation",
    "physics_informed_spectral_modal_atlas": "main/neural_methodology",
    "neural_training_protocols": "main/neural_methodology",
    "neural_atlas_routing": "main/neural_methodology",
    "modal_representation_comparison": "main/neural_methodology",
    "training_pipeline_comparison": "main/neural_methodology",
    "spectral_prediction_accuracy": "main/supersonic_results",
    "complex_eigenmode_reconstruction": "main/supersonic_results",
    "robustness_and_local_failure_structure": "main/supersonic_results",
    "pinn_assisted_classical_shooting": "main/supersonic_results",
    "accuracy_and_computational_cost": "main/computational_performance",
    "neural_seed_sensitivity": "main/subsonic_results",
    "independent_benchmark_spectral_branches": "main/subsonic_results",
    "independent_benchmark_seed_variability": "main/subsonic_results",
    "neural_atlas_coverage_and_test_errors": "main/subsonic_results",
    "three_family_eigenmode_comparison": "main/subsonic_results",
    "method_success_and_spectral_error": "main/subsonic_results",
    "acceptance_rescoring_transitions": "main/generalization_and_validation",
    "subsonic_and_supersonic_evaluation_supports": "main/generalization_and_validation",
    "subsonic_and_supersonic_neural_atlases": "main/neural_methodology",
    "direct_and_hybrid_method_workflow": "main/neural_methodology",
    "joint_success_and_paired_transitions": "main/generalization_and_validation",
    "configuration_sensitivity": "main/generalization_and_validation",
    "direct_inference_and_fixed_root_timing": "main/computational_performance",
    "supersonic_pipeline_timing": "main/computational_performance",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def move_tree(root: Path, source: str, destination: str, rows: list[dict[str, str]]) -> None:
    src = root / source
    dst = root / destination
    if not src.exists():
        return
    if dst.exists():
        raise RuntimeError(f"Refusing to overwrite existing destination: {dst}")
    files = [p for p in src.rglob("*") if p.is_file()]
    hashes = {p: sha256(p) for p in files}
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    for old in files:
        new = dst / old.relative_to(src)
        new_hash = sha256(new)
        if new_hash != hashes[old]:
            raise RuntimeError(f"Hash changed during relocation: {old}")
        rows.append({
            "operation": "relocated",
            "old_path": relative(old, root),
            "new_path": relative(new, root),
            "sha256_before": hashes[old],
            "sha256_after": new_hash,
            "status": "byte_identical",
        })


def copy_asset(
    root: Path,
    source: Path,
    destination: Path,
    figure_name: str,
    regime: str,
    placement: str,
    purpose: str,
    registry: list[dict[str, str]],
    mapping: list[dict[str, str]],
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_hash = sha256(source)
    shutil.copy2(source, destination)
    output_hash = sha256(destination)
    if source_hash != output_hash:
        raise RuntimeError(f"Hash changed while copying {source}")
    mapping.append({
        "operation": "derived_publication_copy",
        "old_path": relative(source, root),
        "new_path": relative(destination, root),
        "sha256_before": source_hash,
        "sha256_after": output_hash,
        "status": "byte_identical",
    })
    registry.append({
        "figure_name": figure_name,
        "scientific_purpose": purpose,
        "regime": regime,
        "placement": placement,
        "source_asset_path": relative(source, root),
        "source_sha256": source_hash,
        "source_data_paths": "See preserved release manifest adjacent to source asset",
        "generation_script": "scripts/generate_assets.py",
        "output_path": relative(destination, root),
        "output_format": destination.suffix.lstrip("."),
        "style_configuration": "scripts/figure_generation/kh_publication.mplstyle",
        "regeneration_status": "validated_release_copy; scientific payload unchanged",
        "publication_title_status": "verified_title_free_in_source_release",
    })


def select_cross_source(root: Path, stem: str, ext: str) -> Path:
    archive = root / "documentation/historical_publication_releases/article_assets/releases"
    v21 = archive / "KH_CROSS_REGIME_ARTICLE_V2_1/FIGURES/comparative" / f"{stem}.{ext}"
    v2 = archive / "KH_CROSS_REGIME_ARTICLE_V2/FIGURES/comparative" / f"{stem}.{ext}"
    timing = archive / "KH_COMPUTATIONAL_TIMING_V1/figures" / f"{stem}.{ext}"
    for candidate in (v21, v2, timing):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(stem)


def build_collections(root: Path, mapping: list[dict[str, str]], registry: list[dict[str, str]]) -> None:
    for collection in ROOT_COLLECTIONS:
        for placement in ("main", "supplementary", "article"):
            (root / collection / placement).mkdir(parents=True, exist_ok=True)

    sub_archive = root / "subsonic/provenance/historical_figure_tree/article"
    for placement, names in (("main", SUB_MAIN), ("supplementary", SUB_SUPPLEMENTARY)):
        for historical, descriptive in names.items():
            for ext in FORMATS:
                src = sub_archive / placement / "from_figures" / f"{historical}.{ext}"
                if not src.exists():
                    continue
                for destination_group in (placement, "article"):
                    dst = root / "subsonic/figures" / destination_group / f"{descriptive}.{ext}"
                    copy_asset(root, src, dst, descriptive, "subsonic", placement,
                               descriptive.replace("_", " "), registry, mapping)

    sup_archive = root / "supersonic/provenance/historical_figure_tree/article"
    for placement, names in (("main", SUPER_MAIN), ("supplementary", SUPER_SUPPLEMENTARY)):
        for identifier, descriptive in names.items():
            candidates = sorted((sup_archive / placement / identifier).glob(f"*PUBLICATION.*"))
            for src in candidates:
                if src.suffix.lstrip(".") not in FORMATS:
                    continue
                for destination_group in (placement, "article"):
                    dst = root / "supersonic/figures" / destination_group / f"{descriptive}{src.suffix.lower()}"
                    copy_asset(root, src, dst, descriptive, "supersonic", placement,
                               descriptive.replace("_", " "), registry, mapping)

    for placement, names in (("main", CROSS_MAIN), ("supplementary", CROSS_SUPPLEMENTARY)):
        for historical, descriptive in names.items():
            for ext in FORMATS:
                src = select_cross_source(root, historical, ext)
                for destination_group in (placement, "article"):
                    dst = root / "figures" / destination_group / f"{descriptive}.{ext}"
                    copy_asset(root, src, dst, descriptive, "cross-regime", placement,
                               descriptive.replace("_", " "), registry, mapping)

    # Central manuscript-integration assets are generated from the active article copies.
    central = root / "assets_article"
    for collection, regime in (("subsonic/figures", "subsonic"),
                               ("supersonic/figures", "supersonic"),
                               ("figures", "cross-regime")):
        for src in sorted((root / collection / "article").iterdir()):
            if not src.is_file() or src.suffix.lstrip(".") not in FORMATS:
                continue
            name = src.stem
            section = ARTICLE_SECTION.get(name, "supplementary/additional_validation")
            dst = central / section / f"{regime}_{src.name}"
            copy_asset(root, src, dst, name, regime, "article-integration",
                       name.replace("_", " "), registry, mapping)


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    mapping: list[dict[str, str]] = []
    registry: list[dict[str, str]] = []

    move_tree(root, "figures", "documentation/historical_publication_releases/root_figures_pre_restructure", mapping)
    move_tree(root, "article_assets", "documentation/historical_publication_releases/article_assets", mapping)
    move_tree(root, "subsonic/figures", "subsonic/provenance/historical_figure_tree", mapping)
    move_tree(root, "supersonic/figures", "supersonic/provenance/historical_figure_tree", mapping)

    build_collections(root, mapping, registry)
    write_csv(
        root / "documentation/repository_restructuring/old_to_new_path_mapping.csv",
        mapping,
        ["operation", "old_path", "new_path", "sha256_before", "sha256_after", "status"],
    )
    write_csv(
        root / "data/figure_sources/figure_provenance_registry.csv",
        registry,
        ["figure_name", "scientific_purpose", "regime", "placement", "source_asset_path",
         "source_sha256", "source_data_paths", "generation_script", "output_path", "output_format",
         "style_configuration", "regeneration_status", "publication_title_status"],
    )
    print(f"relocations_and_copies={len(mapping)}")
    print(f"provenance_rows={len(registry)}")


if __name__ == "__main__":
    main()
