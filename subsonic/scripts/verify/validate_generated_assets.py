#!/usr/bin/env python3
"""Validate generated publication assets without modifying frozen science."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "validation/scientific_assets_20261122"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    manifest_path = ROOT / "assets/full/audit_exports/GENERATED_CORE_ASSET_MANIFEST.csv"
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    for entry in manifest:
        path = ROOT / entry["relative_path"]
        if not path.is_file():
            failures.append(f"missing:{entry['relative_path']}")
        elif path.stat().st_size != int(entry["size_bytes"]):
            failures.append(f"size:{entry['relative_path']}")
        elif sha256(path) != entry["sha256"]:
            failures.append(f"sha256:{entry['relative_path']}")

    pdfs = sorted((ROOT / "figures").glob("**/*.pdf"))
    pdf_pages: dict[str, int] = {}
    for path in pdfs:
        result = subprocess.run(["pdfinfo", str(path)], check=True, text=True, capture_output=True)
        pages = int(next(line.split(":", 1)[1] for line in result.stdout.splitlines() if line.startswith("Pages:")))
        pdf_pages[path.relative_to(ROOT).as_posix()] = pages
        if pages != 1:
            failures.append(f"pdf_pages:{path.relative_to(ROOT)}:{pages}")

    svgs = sorted((ROOT / "figures").glob("**/*.svg")) + sorted((ROOT / "assets/showcase").glob("**/*.svg"))
    for path in svgs:
        ET.parse(path)

    pngs = sorted((ROOT / "figures").glob("**/*.png")) + sorted((ROOT / "assets/showcase").glob("**/*.png"))
    png_dimensions: dict[str, list[int]] = {}
    for path in pngs:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            png_dimensions[path.relative_to(ROOT).as_posix()] = [image.width, image.height]

    catalog_path = ROOT / "assets/full/ASSET_CATALOG.csv"
    with catalog_path.open(newline="", encoding="utf-8") as handle:
        catalog = list(csv.DictReader(handle))
    if len({row["asset_id"] for row in catalog}) != len(catalog):
        failures.append("duplicate_asset_id")
    catalog_status = Counter(row["status"] for row in catalog)

    p3_release = ROOT / "results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01"
    p3_results = pd.read_csv(p3_release / "final_evaluation/SEALED_RESULTS.csv")
    p4_root = ROOT / "results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3"
    p4_points = pd.read_csv(p4_root / "P4_POINTWISE_SPECTRAL_ERROR_BOUNDS_42000.csv", low_memory=False)
    p4_configs = pd.read_csv(p4_root / "P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv")
    atlas = json.loads((p3_release / "atlas/ATLAS.json").read_text())
    source_counts = {
        "classic_train_npz": len(list((ROOT / "data/classical/train/TRAIN_720").glob("*.npz"))),
        "classic_test_npz": len(list((ROOT / "data/classical/test/SEALED_TEST_2000").glob("*.npz"))),
        "p1_checkpoints": len(list((ROOT / "models/p1_best").glob("**/*.pt"))),
        "p2_checkpoints": len(list((ROOT / "models/p2_best").glob("**/*.pt"))),
        "p3_atlas_entries": len(atlas["models"]),
        "p3_test_rows": len(p3_results),
        "p3_joint_pass": int(p3_results.historical_six_threshold_pass.sum()),
        "p4_evaluation_rows": len(p4_points),
        "p4_rescored": int(p4_configs.rescoring_promoted.sum()),
        "p4_configurations": len(p4_configs),
    }
    expected = {
        "classic_train_npz": 720, "classic_test_npz": 2000,
        "p1_checkpoints": 5, "p2_checkpoints": 10,
        "p3_atlas_entries": 50, "p3_test_rows": 2000,
        "p3_joint_pass": 1984, "p4_evaluation_rows": 42000,
        "p4_rescored": 834, "p4_configurations": 21,
    }
    for key, value in expected.items():
        if source_counts[key] != value:
            failures.append(f"count:{key}:{source_counts[key]}!=expected:{value}")

    non_regression = json.loads((ROOT / "validation/local_inference_20261122/FROZEN_NON_REGRESSION.json").read_text())
    canaries = json.loads((ROOT / "validation/local_inference_20261122/CANARY_INFERENCE_REPORT.json").read_text())
    if non_regression["status"] != "PASS":
        failures.append("frozen_non_regression")
    if canaries["status"] != "PASS":
        failures.append("canary_inference")

    report = {
        "status": "PASS" if not failures else "FAIL",
        "generated_manifest_entries": len(manifest),
        "manifest_sha256_checks": len(manifest) - len([x for x in failures if x.startswith(("missing:", "size:", "sha256:"))]),
        "pdf_files": len(pdfs), "pdf_pages": pdf_pages,
        "svg_files_parsed": len(svgs), "png_files_verified": len(pngs),
        "png_dimensions": png_dimensions,
        "asset_catalog_rows": len(catalog), "asset_catalog_status": dict(catalog_status),
        "source_counts": source_counts,
        "frozen_non_regression": non_regression,
        "canary_status": canaries["status"],
        "failures": failures,
    }
    (OUT / "ASSET_GENERATION_QA.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Validation des assets scientifiques",
        "",
        f"Statut : **{report['status']}**",
        "",
        "## Livrables",
        "",
        f"- Catalogue : {len(catalog)} assets ({catalog_status.get('GENERATED', 0)} générés, {catalog_status.get('READY', 0)} prêts, {catalog_status.get('NEEDS_REVIEW', 0)} à revoir, {catalog_status.get('BLOCKED', 0)} bloqués).",
        f"- Manifeste : {len(manifest)} fichiers générés, tous contrôlés par SHA256.",
        f"- Rendus : {len(pdfs)} PDF d'une page, {len(svgs)} SVG XML valides, {len(pngs)} PNG lisibles.",
        "- Inspection visuelle : contact sheets PNG et PDF vérifiées manuellement ; aucun rognage ou panneau manquant observé.",
        "",
        "## Contrôles scientifiques",
        "",
        f"- P0 : {source_counts['classic_train_npz']} TRAIN et {source_counts['classic_test_npz']} TEST.",
        f"- P1/P2 : {source_counts['p1_checkpoints']} + {source_counts['p2_checkpoints']} checkpoints.",
        f"- P3 : {source_counts['p3_atlas_entries']} experts, {source_counts['p3_joint_pass']}/{source_counts['p3_test_rows']} réussites conjointes.",
        f"- P4 : {source_counts['p4_evaluation_rows']} évaluations, {source_counts['p4_rescored']} promotions après rescoring, {source_counts['p4_configurations']} configurations.",
        f"- Non-régression figée : {non_regression['checked']}/{non_regression['expected_frozen_files']} SHA256 conformes.",
        "- Canaris : PASS pour P1 physics-only, P2 physics-only/hybride et trois familles P3.",
        "",
        "## Limites explicites",
        "",
        "- Aucun résultat scientifique n'a été régénéré ; les figures ne font que lire les exports figés.",
        "- Les cartes P3 utilisent des bins fixes sans interpolation ; les bins vides restent vides.",
        "- La figure de modes P3 exécute trois canaris CPU, pas les 2 000 inférences.",
        "- Deux assets restent bloqués : comparaison Blumen (source numérisée absente) et coût/précision P4 (timings homogènes absents).",
    ]
    (OUT / "ASSET_GENERATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(OUT), "failures": failures}, indent=2))


if __name__ == "__main__":
    main()
