#!/usr/bin/env python3
"""Synchronize manuscript assets from authoritative publication outputs.

This utility copies graphics only.  It never imports or executes scientific
solvers.  Regenerated legacy figures are taken from the reviewed staging
directory until their protected active subsonic destinations are explicitly
authorized for replacement.  New cross-regime compositions are first copied
to ``figures/article`` and then synchronized byte-for-byte to ``assets_article``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGENERATED = Path("/private/tmp/article_kh_graphical_regeneration_staging_all/canonical")
DEFAULT_COMPOSITIONS = Path("/private/tmp/article_kh_manuscript_compositions")
DEFAULT_COMPOSITION_DATA = Path("/private/tmp/article_kh_manuscript_composition_data")
DEFAULT_COMPOSITION_MANIFEST = Path("/private/tmp/article_kh_manuscript_composition_manifest.csv")
FORMATS = ("pdf", "png", "svg")


@dataclass(frozen=True)
class Asset:
    destination_dir: str
    destination_stem: str
    source_stem: str
    source_collection: str
    classification: str
    purpose: str


MAIN_03 = "main/section_03_classical_reference_solutions"
MAIN_04 = "main/section_04_physics_informed_spectral_atlas/subsection_04_02_atlas_construction_and_routing"
MAIN_0502 = "main/section_05_results/subsection_05_02_atlas_accuracy_robustness_and_continuity"
MAIN_0503 = "main/section_05_results/subsection_05_03_independent_generalization_and_shooting"
MAIN_0505 = "main/section_05_results/subsection_05_05_computational_efficiency_and_construction_costs"
S1 = "supplementary/section_s01_subsonic_regime"
S2 = "supplementary/section_s02_supersonic_regime"
S3 = "supplementary/section_s03_independent_references_and_numerical_precision"
S4 = "supplementary/section_s04_additional_comparisons_and_atlas_diagnostics"
S5 = "supplementary/section_s05_ablation_of_explicit_physical_losses"
S6 = "supplementary/section_s06_computational_performance_and_resource_accounting"


ASSETS = [
    Asset(MAIN_03, "classical_spectral_landscapes_and_evaluation_supports", "classical_spectral_landscapes_and_evaluation_supports", "composition", "Main article", "Cross-regime classical landscapes and sampled supports."),
    Asset(MAIN_04, "subsonic_and_supersonic_atlas_geometry", "subsonic_and_supersonic_atlas_geometry", "composition", "Main article", "Cross-regime atlas geometry and modal representations."),
    Asset(MAIN_04, "subsonic_atlas_geometry_and_modal_representations", "modal_representation_comparison", "subsonic", "Alternative publication composition", "Individual subsonic atlas geometry and modal representations."),
    Asset(MAIN_04, "supersonic_atlas_geometry_and_training_anchors", "physics_informed_spectral_modal_atlas", "supersonic", "Alternative publication composition", "Individual supersonic atlas geometry, routing, and anchors."),
    Asset(MAIN_0502, "spectral_and_modal_accuracy_maps", "spectral_and_modal_accuracy_maps", "composition", "Main article", "Canonical cross-regime spectral and modal accuracy."),
    Asset(MAIN_0502, "complex_eigenmode_reconstruction", "complex_eigenmode_reconstruction", "composition", "Main article", "Cross-regime complex eigenmode reconstruction."),
    Asset(MAIN_0503, "historical_and_independent_method_comparison", "historical_and_independent_method_comparison", "composition", "Main article", "Five-method historical and independent comparison."),
    Asset(MAIN_0505, "computational_performance_comparison", "computational_performance_comparison", "composition", "Main article", "Online timing and offline resource comparison."),

    Asset(S1, "subsonic_classical_reference_refinement_ecdf", "classical_refinement_error_distributions", "subsonic", "Supplementary Material", "Classical refinement error distributions."),
    Asset(S1, "subsonic_blumen_growth_rate_validation", "classical_blumen_branch_validation", "subsonic", "Supplementary Material", "Blumen growth-rate validation."),
    Asset(S1, "subsonic_classical_spectral_landscape", "classical_spectral_landscape", "subsonic", "Supplementary Material", "Complete subsonic classical spectral landscape."),
    Asset(S1, "subsonic_physics_only_and_hybrid_spectral_branches", "independent_benchmark_spectral_branches", "subsonic", "Supplementary Material", "Physics-only and hybrid spectral branches."),
    Asset(S1, "subsonic_representative_classical_eigenmode", "representative_classical_eigenmode", "subsonic", "Supplementary Material", "Representative classical eigenmode."),
    Asset(S1, "subsonic_neural_training_protocols", "neural_training_protocols", "subsonic", "Supplementary Material", "Modal initialization, pretraining, and joint optimization."),
    Asset(S1, "subsonic_neural_training_history", "neural_training_history", "subsonic", "Supplementary Material", "Selected training histories."),
    Asset(S1, "subsonic_modal_error_diagnostics", "modal_error_diagnostics", "subsonic", "Supplementary Material", "Additional subsonic modal-error diagnostics."),

    Asset(S2, "supersonic_classical_spectral_landscape", "classical_supersonic_instability", "supersonic", "Supplementary Material", "Complete sampled supersonic classical landscape."),
    Asset(S2, "supersonic_classical_reference_certification", "classical_reference_certification", "supersonic", "Supplementary Material", "Classical spectral and modal certification."),
    Asset(S2, "subsonic_and_supersonic_training_pipeline_comparison", "training_pipeline_comparison", "supersonic", "Supplementary Material", "Cross-regime training-pipeline comparison."),
    Asset(S2, "subsonic_and_supersonic_configuration_sensitivity", "configuration_sensitivity", "cross-regime", "Supplementary Material", "Historical configuration sensitivity."),
    Asset(S2, "historical_random_multistart_comparison", "random_multistart_sensitivity", "cross-regime", "Supplementary Material", "Historical random-multistart sensitivity."),
    Asset(S2, "supersonic_spectral_prediction_accuracy", "spectral_prediction_accuracy", "supersonic", "Supplementary Material", "Detailed supersonic spectral errors."),
    Asset(S2, "supersonic_robustness_and_local_failure_structure", "robustness_and_local_failure_structure", "supersonic", "Supplementary Material", "Robustness and local failure structure."),

    Asset(S3, "historical_evaluation_supports", "subsonic_and_supersonic_evaluation_supports", "cross-regime", "Supplementary Material", "Historical evaluation supports."),
    Asset(S3, "subsonic_classical_refinement_error_maps", "classical_refinement_error_maps", "subsonic", "Supplementary Material", "Classical refinement maps."),
    Asset(S3, "supersonic_additional_classical_certification", "additional_classical_certification", "supersonic", "Supplementary Material", "Additional classical certification."),
    Asset(S3, "supersonic_local_spectral_branch_multiplicity", "local_spectral_branch_multiplicity", "supersonic", "Supplementary Material", "Local branch multiplicity diagnostic."),
    Asset(S3, "subsonic_local_branch_continuity", "local_branch_continuity", "subsonic", "Supplementary Material", "Local continuation diagnostic."),

    Asset(S4, "historical_method_success_and_paired_transitions", "joint_success_and_paired_transitions", "cross-regime", "Supplementary Material", "Historical three-method success and paired transitions."),
    Asset(S4, "subsonic_acceptance_rescoring_transitions", "acceptance_rescoring_transitions", "subsonic", "Supplementary Material", "Acceptance-threshold rescoring transitions."),
    Asset(S4, "subsonic_method_success_and_spectral_error", "method_success_and_spectral_error", "subsonic", "Supplementary Material", "Method success and spectral errors."),
    Asset(S4, "subsonic_paired_initialization_method_outcomes", "paired_initialization_method_outcomes", "subsonic", "Supplementary Material", "Paired initialization outcomes."),
    Asset(S4, "subsonic_neural_atlas_error_distributions", "neural_atlas_error_distributions", "subsonic", "Supplementary Material", "Canonical atlas error distributions."),
    Asset(S4, "subsonic_physical_residual_diagnostics", "physical_residual_diagnostics", "subsonic", "Supplementary Material", "Physical residual diagnostics."),

    Asset(S5, "physics_informed_vs_data_only_ablation", "physics_informed_vs_data_only_ablation", "composition", "Supplementary Material", "Paired physical-loss ablation on selected experts."),

    Asset(S6, "historical_spectral_search_timing", "historical_spectral_search_timing", "cross-regime", "Supplementary Material", "Historical spectral-search timing scopes."),
    Asset(S6, "repeated_direct_inference_and_fixed_root_timing", "direct_inference_and_fixed_root_timing", "cross-regime", "Supplementary Material", "Repeated inference and fixed-root reconstruction timing."),
    Asset(S6, "supersonic_pipeline_timing", "supersonic_pipeline_timing", "cross-regime", "Supplementary Material", "Supersonic pipeline timing components."),
    Asset(S6, "supersonic_accuracy_and_computational_cost", "accuracy_and_computational_cost", "supersonic", "Supplementary Material", "Supersonic accuracy and cost diagnostics."),
]


README_TEXT = {
    MAIN_03: "Main Figure 1: validated classical landscapes and sampled evaluation supports.",
    MAIN_04: "Main Figure 2 and its two individual cross-regime source layouts.",
    MAIN_0502: "Main Figures 3 and 4: canonical accuracy and complex eigenmodes.",
    MAIN_0503: "Main Figure 5: historical and independent five-method comparison.",
    MAIN_0505: "Main Figure 6: independent timing scopes and documented construction costs.",
    S1: "Publication-ready evidence specific to the subsonic regime.",
    S2: "Publication-ready evidence specific to the supersonic regime and retained cross-regime comparisons currently placed in S2.",
    S3: "Independent supports, classical precision, multiplicity, and local continuation diagnostics.",
    S4: "Additional method comparisons, acceptance diagnostics, and physical-residual evidence.",
    S5: "Paired physical-loss ablation for selected experts only: 468 subsonic and 725 supersonic predictions.",
    S6: "Detailed timing scopes and computational-resource accounting. CPU and GPU allocations remain separate.",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def active_source(collection: str, stem: str, suffix: str) -> Path:
    if collection == "subsonic":
        return ROOT / f"subsonic/figures/article/{stem}.{suffix}"
    if collection == "supersonic":
        return ROOT / f"supersonic/figures/article/{stem}.{suffix}"
    if collection == "cross-regime":
        return ROOT / f"figures/article/{stem}.{suffix}"
    raise ValueError(collection)


def resolve_source(asset: Asset, suffix: str, regenerated: Path, compositions: Path) -> Path:
    if asset.source_collection == "composition":
        source = ROOT / f"figures/article/{asset.source_stem}.{suffix}"
    else:
        staged = regenerated / f"{asset.source_stem}.{suffix}"
        source = staged if staged.exists() else active_source(asset.source_collection, asset.source_stem, suffix)
    if not source.is_file():
        raise FileNotFoundError(source)
    return source


def materialize_compositions(compositions: Path) -> None:
    """Promote reviewed staged compositions to their canonical repository path."""
    destination_dir = ROOT / "figures/article"
    destination_dir.mkdir(parents=True, exist_ok=True)
    stems = sorted({asset.source_stem for asset in ASSETS if asset.source_collection == "composition"})
    for stem in stems:
        for suffix in FORMATS:
            source = compositions / f"{stem}.{suffix}"
            if not source.is_file():
                raise FileNotFoundError(source)
            destination = destination_dir / source.name
            shutil.copy2(source, destination)
            if sha256(source) != sha256(destination):
                raise RuntimeError(f"Canonical composition hash mismatch: {destination}")


def materialize_composition_provenance(data_source: Path, manifest_source: Path) -> None:
    destination = ROOT / "data/figure_sources/manuscript_compositions"
    destination.mkdir(parents=True, exist_ok=True)
    for source in sorted(data_source.glob("*.csv")):
        shutil.copy2(source, destination / source.name)
    shutil.copy2(manifest_source, destination / "MANUSCRIPT_COMPOSITION_GENERATION_MANIFEST.csv")


def write_readmes(root: Path) -> None:
    (root / "README.md").write_text(
        "# Manuscript figures\n\nThis directory contains synchronized graphics only. Numerical data, manifests, and plotting code remain under `data/` and `scripts/`. PDF is preferred for LaTeX.\n",
        encoding="utf-8",
    )
    for relative, description in README_TEXT.items():
        directory = root / relative
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "README.md").write_text(
            f"# {Path(relative).name.replace('_', ' ').title()}\n\n{description}\n\nEvery graphic is provided as PDF, SVG, and PNG. Copies are verified byte-for-byte against the recorded authoritative output.\n",
            encoding="utf-8",
        )
    for relative, description in {
        "main": "Main-article publication figures organized by the current manuscript structure.",
        "main/section_04_physics_informed_spectral_atlas": "Assets for Section 4 of the manuscript.",
        "main/section_05_results": "Assets for Section 5 of the manuscript.",
        "supplementary": "Supplementary figures organized by sections S1--S6.",
    }.items():
        directory = root / relative
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "README.md").write_text(f"# {Path(relative).name.replace('_', ' ').title()}\n\n{description}\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=ROOT / "assets_article")
    parser.add_argument("--regenerated-dir", type=Path, default=DEFAULT_REGENERATED)
    parser.add_argument("--compositions-dir", type=Path, default=DEFAULT_COMPOSITIONS)
    parser.add_argument("--composition-data-dir", type=Path, default=DEFAULT_COMPOSITION_DATA)
    parser.add_argument("--composition-manifest", type=Path, default=DEFAULT_COMPOSITION_MANIFEST)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/figure_sources/manuscript_asset_sync_manifest.csv")
    parser.add_argument("--allow-existing", action="store_true", help="Allow overwrite only for the exact declared files.")
    args = parser.parse_args()
    if args.assets_root.exists() and not args.allow_existing:
        raise RuntimeError(f"Refusing to populate existing directory without --allow-existing: {args.assets_root}")
    materialize_compositions(args.compositions_dir)
    materialize_composition_provenance(args.composition_data_dir, args.composition_manifest)
    args.assets_root.mkdir(parents=True, exist_ok=True)
    write_readmes(args.assets_root)
    records = []
    for asset in ASSETS:
        for suffix in FORMATS:
            source = resolve_source(asset, suffix, args.regenerated_dir, args.compositions_dir)
            destination = args.assets_root / asset.destination_dir / f"{asset.destination_stem}.{suffix}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            source_hash = sha256(source)
            destination_hash = sha256(destination)
            if source_hash != destination_hash:
                raise RuntimeError(f"Synchronization hash mismatch: {destination}")
            records.append({
                "publication_filename": asset.destination_stem,
                "classification": asset.classification,
                "scientific_purpose": asset.purpose,
                "source_path": source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else str(source),
                "destination_path": destination.relative_to(ROOT).as_posix(),
                "format": suffix,
                "sha256": destination_hash,
                "identity_verified": "PASS",
            })
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"assets={len(ASSETS)} exports={len(records)} manifest={args.manifest}")


if __name__ == "__main__":
    main()
