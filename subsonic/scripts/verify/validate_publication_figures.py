#!/usr/bin/env python3
"""Validate article variants and integrated canonical P4/P0 exports."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pdfplumber
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
ARTICLE = ROOT / "figures/article"
CORRECTED_MANIFEST = ROOT / "assets/full/audit_exports/CORRECTED_P0_P4_ASSET_MANIFEST.csv"
INTEGRATION_AUDIT = ROOT / "validation/publication_figures_20261123/CANONICAL_P0_P4_INTEGRATION_AUDIT.json"
REPORT_DIR = ROOT / "validation/publication_figures_20261123"
CORRECTED_PDFS = [
    ROOT / "figures/supplementary/p0_refinement_ecdf.pdf",
    ROOT / "figures/main/p4_method_success_and_spectral_error.pdf",
    ROOT / "figures/main/p4_rescoring_transitions.pdf",
]
CORRECTED_PNGS = [path.with_suffix(".png") for path in CORRECTED_PDFS]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate_manifest(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    results = []
    for row in rows:
        rel = row.get("relative_path") or row.get("path")
        expected = row["sha256"]
        path = ROOT / rel
        actual = sha256(path) if path.is_file() else "MISSING"
        results.append({"path": rel, "expected_sha256": expected, "actual_sha256": actual, "status": "PASS" if actual == expected else "FAIL"})
    return results


def pdf_audit(path: Path) -> dict[str, object]:
    with pdfplumber.open(path) as pdf:
        if len(pdf.pages) != 1:
            raise ValueError(f"Expected one-page figure PDF: {path}")
        page = pdf.pages[0]
        sizes = [round(float(char["size"]), 1) for char in page.chars if str(char.get("text", "")).strip()]
        common = Counter(sizes).most_common(8)
        return {
            "path": str(path.relative_to(ROOT)),
            "pages": len(pdf.pages),
            "width_pt": round(float(page.width), 3),
            "height_pt": round(float(page.height), 3),
            "dominant_font_sizes_pt": ";".join(f"{size}:{count}" for size, count in common),
            "minimum_character_size_pt": min(sizes) if sizes else None,
            "maximum_character_size_pt": max(sizes) if sizes else None,
            "extractable_text": bool(page.extract_text()),
        }


def png_audit(path: Path) -> dict[str, object]:
    with Image.open(path) as image:
        dpi = image.info.get("dpi", (None, None))
        return {
            "path": str(path.relative_to(ROOT)),
            "width_px": image.width,
            "height_px": image.height,
            "dpi_x": round(float(dpi[0]), 1) if dpi[0] else None,
            "dpi_y": round(float(dpi[1]), 1) if dpi[1] else None,
            "status": "PASS" if dpi[0] and dpi[0] >= 300 and dpi[1] and dpi[1] >= 300 else "FAIL",
        }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    article_manifest = read_manifest(ARTICLE / "audit/ARTICLE_FIGURE_MANIFEST.csv")
    corrected_manifest = read_manifest(CORRECTED_MANIFEST)
    manifest_results = validate_manifest(article_manifest) + validate_manifest(corrected_manifest)
    pdf_rows = [pdf_audit(path) for path in sorted(ARTICLE.glob("*.pdf"))]
    pdf_rows += [pdf_audit(path) for path in CORRECTED_PDFS]
    png_rows = [png_audit(path) for path in sorted(ARTICLE.glob("*.png"))]
    png_rows += [png_audit(path) for path in CORRECTED_PNGS]
    source_audit = json.loads(INTEGRATION_AUDIT.read_text(encoding="utf-8"))
    article_generation = read_manifest(ARTICLE / "audit/ARTICLE_FIGURE_GENERATION_AUDIT.csv")
    status = "PASS" if (
        all(row["status"] == "PASS" for row in manifest_results)
        and all(row["status"] == "PASS" for row in png_rows)
        and source_audit["status"] == "PASS"
        and source_audit["frozen_sources_unchanged"]
        and all(row["fingerprint_status"] == "PASS" and row["color_status"] == "PASS" for row in article_generation)
    ) else "FAIL"
    write_csv(REPORT_DIR / "SHA256_VALIDATION.csv", manifest_results)
    write_csv(REPORT_DIR / "PDF_TYPOGRAPHY_AUDIT.csv", pdf_rows)
    write_csv(REPORT_DIR / "PNG_EXPORT_AUDIT.csv", png_rows)
    summary = {
        "status": status,
        "article_figures": len(list(ARTICLE.glob("*.pdf"))),
        "article_exports": len(article_manifest),
        "corrected_canonical_figures": len(CORRECTED_PDFS),
        "corrected_export_manifest_entries": len(corrected_manifest),
        "sha256_pass": sum(row["status"] == "PASS" for row in manifest_results),
        "sha256_total": len(manifest_results),
        "png_dpi_pass": sum(row["status"] == "PASS" for row in png_rows),
        "png_total": len(png_rows),
        "frozen_sources_unchanged": source_audit["frozen_sources_unchanged"],
        "journal_status": "JOURNAL_TEMPLATE_PENDING",
        "author_approval": "P0-05_P4-01_P4-04_APPROVED",
    }
    (REPORT_DIR / "VALIDATION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
