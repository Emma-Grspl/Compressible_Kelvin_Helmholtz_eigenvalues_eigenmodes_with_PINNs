#!/usr/bin/env python3
"""Build side-by-side previews of canonical titled and article figures."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
SELECTION = ROOT / "manuscript/FIGURE_SELECTION.csv"
OUT = ROOT / "figures/article/previews/comparisons"
SELECTED = ["GEN-01", "P0-01", "P0-05", "P1-01", "P2-01", "P3-04", "P3-01", "P3-02", "P4-01", "P4-04"]
ARTICLE_STEMS = {
    "GEN-01": "training_schematics_p1_p2_p3_article",
    "P0-01": "p0_classical_spectral_landscape_article",
    "P0-05": "p0_refinement_ecdf_article",
    "P1-01": "p1_seed_sensitivity_article",
    "P2-01": "p2_best_spectral_branches_article",
    "P3-04": "p3_routing_article",
    "P3-01": "p3_atlas_coverage_and_test_errors_article",
    "P3-02": "p3_three_family_mode_comparisons_article",
    "P4-01": "p4_method_success_and_spectral_error_article",
    "P4-04": "p4_rescoring_transitions_article",
}


def scaled(image: Image.Image, height: int) -> Image.Image:
    width = round(image.width * height / image.height)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def main() -> None:
    with SELECTION.open(newline="", encoding="utf-8") as stream:
        rows = {row["asset_id"]: row for row in csv.DictReader(stream)}
    OUT.mkdir(parents=True, exist_ok=True)
    index_rows = []
    for asset_id in SELECTED:
        canonical_pdf = ROOT / rows[asset_id]["canonical_path"]
        canonical_png = canonical_pdf.with_suffix(".png")
        article_png = ROOT / "figures/article" / f"{ARTICLE_STEMS[asset_id]}.png"
        if not canonical_png.is_file() or not article_png.is_file():
            raise FileNotFoundError(f"Missing preview source for {asset_id}")
        left = scaled(Image.open(canonical_png).convert("RGB"), 760)
        right = scaled(Image.open(article_png).convert("RGB"), 760)
        header = 62
        gap = 22
        canvas = Image.new("RGB", (left.width + right.width + gap, 760 + header), "white")
        canvas.paste(left, (0, header))
        canvas.paste(right, (left.width + gap, header))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=24)
        draw.text((12, 15), f"{asset_id} · canonical repository version (with title)", fill="black", font=font)
        draw.text((left.width + gap + 12, 15), "article candidate (without main title)", fill="black", font=font)
        output = OUT / f"{asset_id.lower().replace('-', '_')}_canonical_vs_article.png"
        canvas.save(output, dpi=(180, 180), optimize=True)
        index_rows.append(
            {
                "asset_id": asset_id,
                "canonical_png": str(canonical_png.relative_to(ROOT)),
                "article_png": str(article_png.relative_to(ROOT)),
                "comparison_preview": str(output.relative_to(ROOT)),
                "author_approval": "APPROVED" if asset_id in {"P0-05", "P4-01", "P4-04"} else "PENDING",
                "journal_status": "JOURNAL_TEMPLATE_PENDING",
            }
        )
    with (OUT / "COMPARISON_INDEX.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=index_rows[0].keys())
        writer.writeheader()
        writer.writerows(index_rows)
    print(f"PASS built {len(index_rows)} article comparison previews")


if __name__ == "__main__":
    main()
