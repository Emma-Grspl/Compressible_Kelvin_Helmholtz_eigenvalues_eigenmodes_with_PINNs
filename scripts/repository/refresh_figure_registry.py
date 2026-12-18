#!/usr/bin/env python3
"""Refresh output hashes and exact preserved generator paths after materialization."""

from __future__ import annotations

import csv
import hashlib
import os
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "data/figure_sources/figure_provenance_registry.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generator(row: dict[str, str]) -> str:
    name = row["figure_name"]
    if row["regime"] == "subsonic":
        base = "subsonic/provenance/historical_figure_tree/generation_scripts/generate_figures/"
        if name == "classical_blumen_branch_validation":
            return base + "generate_p0_blumen_overlay_validation.py"
        if name == "modal_representation_comparison":
            return base + "generate_p3_modal_formulations.py"
        return base + "generate_article_figures.py"
    if row["regime"] == "supersonic":
        base = "supersonic/provenance/historical_figure_tree/historical/GENERATION_SCRIPTS/"
        if name == "classical_supersonic_instability":
            return base + "generate_f01_classical_fix1.py"
        if name == "complex_eigenmode_reconstruction":
            return base + "generate_f04_complex_eigenmodes.py"
        if name == "training_pipeline_comparison":
            return base + "generate_f08_training_pipeline.py"
        return base + "generate_section3_assets.py"
    if name in {"direct_inference_and_fixed_root_timing", "supersonic_pipeline_timing", "historical_spectral_search_timing"}:
        return "documentation/historical_publication_releases/article_assets/releases/KH_COMPUTATIONAL_TIMING_V1/generate.py"
    if name in {"direct_and_hybrid_method_workflow", "configuration_sensitivity", "random_multistart_sensitivity"}:
        return "documentation/historical_publication_releases/article_assets/releases/KH_CROSS_REGIME_ARTICLE_V2_1/FIGURE_SOURCES/scripts/build_kh_v21.py"
    return "documentation/historical_publication_releases/article_assets/releases/KH_CROSS_REGIME_ARTICLE_V2/FIGURE_SOURCES/scripts/build_kh_v2.py"


def main() -> None:
    rows = list(csv.DictReader(REGISTRY.open(newline="", encoding="utf-8")))
    fields = list(rows[0])
    for field in ("output_sha256", "original_plotting_script", "materialization_method"):
        if field not in fields:
            fields.append(field)
    for row in rows:
        source = ROOT / row["source_asset_path"]
        output = ROOT / row["output_path"]
        row["source_sha256"] = sha256(source)
        row["output_sha256"] = sha256(output)
        row["original_plotting_script"] = generator(row)
        row["materialization_method"] = (
            "rasterized_from_validated_svg_at_360dpi" if row["output_format"] == "png"
            else "byte_identical_copy_from_validated_release"
        )
    with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=REGISTRY.parent, delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(handle.name)
    os.replace(temporary, REGISTRY)
    print(f"registry_rows={len(rows)}")


if __name__ == "__main__":
    main()
