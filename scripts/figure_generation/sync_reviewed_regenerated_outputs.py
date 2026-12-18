#!/usr/bin/env python3
"""Propagate reviewed regenerated outputs to non-protected active destinations.

The subsonic active figure tree is intentionally excluded pending explicit
authorization.  This script updates only cross-regime and supersonic copies
listed by the existing provenance registry.
"""

from __future__ import annotations

import csv
import hashlib
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "data/figure_sources/figure_provenance_registry.csv"
STAGING = Path("/private/tmp/article_kh_graphical_regeneration_staging_all/canonical")
NAMES = {
    "configuration_sensitivity", "direct_inference_and_fixed_root_timing",
    "historical_spectral_search_timing", "supersonic_pipeline_timing",
    "accuracy_and_computational_cost", "additional_classical_certification",
    "classical_reference_certification", "complex_eigenmode_reconstruction",
    "local_spectral_branch_multiplicity", "pinn_assisted_classical_shooting",
    "robustness_and_local_failure_structure", "spectral_prediction_accuracy",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    with REGISTRY.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    destinations: dict[Path, Path] = {}
    for row in rows:
        if row["figure_name"] not in NAMES or row["registry_entry_type"] != "legacy_active_or_historical_export":
            continue
        relative = row["output_path"]
        if not (relative.startswith("figures/") or relative.startswith("supersonic/figures/")):
            continue
        destination = ROOT / relative
        source = STAGING / f"{row['figure_name']}.{row['output_format']}"
        if source.is_file():
            destinations[destination] = source
    for destination, source in sorted(destinations.items()):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if sha256(source) != sha256(destination):
            raise RuntimeError(f"Hash mismatch: {destination}")
    for row in rows:
        destination = ROOT / row["output_path"]
        if destination in destinations:
            row["output_sha256"] = sha256(destination)
            row["regeneration_status"] = "regenerated_from_validated_source_and_synchronized"
            row["materialization_method"] = "byte_identical_copy_from_reviewed_regenerated_canonical_output"
    with REGISTRY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)
    print(f"unique_figures={len(NAMES)} synchronized_exports={len(destinations)}")


if __name__ == "__main__":
    main()
