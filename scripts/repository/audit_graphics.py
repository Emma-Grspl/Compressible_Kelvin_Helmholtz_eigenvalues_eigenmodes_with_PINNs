#!/usr/bin/env python3
"""Read-only technical audit of active publication graphics."""

from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
COLLECTIONS = (ROOT / "figures", ROOT / "subsonic/figures", ROOT / "supersonic/figures", ROOT / "assets_article")


def legend_font_sizes(svg: Path) -> list[float]:
    """Return the base font size of each legend text artist.

    Matplotlib emits superscripts and subscripts as smaller SVG ``tspan``
    glyphs (for example 14 px inside a 20 px math label).  The publication
    contract applies to the legend text artist's base size, so each text node
    is represented by its largest emitted glyph size.  A genuinely small
    legend remains detectable; mathematical script glyphs do not create a
    false failure.
    """
    sizes: list[float] = []
    tree = ET.parse(svg)
    for group in tree.getroot().iter():
        if not group.attrib.get("id", "").startswith("legend_"):
            continue
        for element in group.iter():
            if not element.tag.endswith("text"):
                continue
            text_sizes: list[float] = []
            for descendant in element.iter():
                style = descendant.attrib.get("style", "")
                text_sizes.extend(float(value) for value in re.findall(r"font-size:\s*([0-9.]+)px", style))
                text_sizes.extend(float(value) for value in re.findall(r"font:\s*([0-9.]+)px", style))
            if text_sizes:
                sizes.append(max(text_sizes))
    return sizes


def main() -> None:
    files = [path for root in COLLECTIONS for path in root.rglob("*") if path.is_file() and path.suffix.lower() in {".pdf", ".png", ".svg"}]
    counts = Counter(path.suffix.lower().lstrip(".") for path in files)
    png_failures = []
    for path in [p for p in files if p.suffix.lower() == ".png"]:
        with Image.open(path) as image:
            dpi = image.info.get("dpi")
        if dpi is None or min(dpi) < 359.5:
            png_failures.append({"path": path.relative_to(ROOT).as_posix(), "dpi": dpi})
    pdf_failures = []
    for path in [p for p in files if p.suffix.lower() == ".pdf"]:
        completed = subprocess.run(["strings", "-n", "8", str(path)], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if "/FontFile" not in completed.stdout:
            pdf_failures.append(path.relative_to(ROOT).as_posix())
    legend_rows = []
    for path in [p for p in files if p.suffix.lower() == ".svg"]:
        sizes = legend_font_sizes(path)
        if sizes:
            legend_rows.append({
                "path": path.relative_to(ROOT).as_posix(),
                "minimum_legend_font_px": min(sizes),
                "maximum_legend_font_px": max(sizes),
                "meets_20pt_contract": min(sizes) >= 20.0,
            })
    legend_failures = [row for row in legend_rows if not row["meets_20pt_contract"]]
    payload = {
        "status": "FAIL_STYLE" if png_failures or pdf_failures or legend_failures else "PASS",
        "file_counts": dict(counts),
        "png_360dpi": {"status": "PASS" if not png_failures else "FAIL", "failures": png_failures},
        "pdf_embedded_font_marker": {"status": "PASS" if not pdf_failures else "FAIL", "failures": pdf_failures},
        "legend_20pt": {
            "status": "PASS" if not legend_failures else "FAIL",
            "svg_with_legends": len(legend_rows),
            "failure_count": len(legend_failures),
            "failures": legend_failures,
            "method": "Base SVG font size per Matplotlib legend text artist (maximum glyph size within each text node, excluding natural subscript/superscript reduction), compared to 20 pt",
        },
        "limitations": [
            "Panel-title versus general-title semantics are taken from the validated PUBLICATION release contract.",
            "PDF font embedding is checked through FontFile markers because pdffonts is unavailable locally.",
        ],
    }
    destination = ROOT / "documentation/repository_restructuring/validation/publication_graphics_audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": payload["status"],
        "file_counts": payload["file_counts"],
        "png_360dpi": payload["png_360dpi"]["status"],
        "pdf_embedded_font_marker": payload["pdf_embedded_font_marker"]["status"],
        "legend_20pt": payload["legend_20pt"]["status"],
        "legend_failures": payload["legend_20pt"]["failure_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
