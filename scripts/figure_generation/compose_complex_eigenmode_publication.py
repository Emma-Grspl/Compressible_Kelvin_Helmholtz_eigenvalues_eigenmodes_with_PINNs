#!/usr/bin/env python3
"""Build the 12-panel complex-eigenmode composition from validated source SVGs.

No curves are recomputed.  The composition preserves the two canonical source
figures, assigns a unique a--l reading order, and replaces source-internal case
identifiers by their archived physical coordinates and representation names.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SUB = ROOT / "subsonic/figures/article/three_family_eigenmode_comparison.svg"
SUP = ROOT / "supersonic/figures/article/complex_eigenmode_reconstruction.svg"
OUTPUTS = [
    ROOT / "figures/article/complex_eigenmode_reconstruction",
    ROOT / "assets_article/main/section_05_results/subsection_05_02_atlas_accuracy_robustness_and_continuity/complex_eigenmode_reconstruction",
]
NS = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", NS)
ET.register_namespace("xlink", XLINK)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def size(root: ET.Element) -> tuple[float, float]:
    values = root.attrib["viewBox"].split()
    return float(values[2]), float(values[3])


def prefix_ids(root: ET.Element, prefix: str) -> None:
    mapping = {}
    for element in root.iter():
        if "id" in element.attrib:
            old = element.attrib["id"]
            mapping[old] = f"{prefix}_{old}"
            element.attrib["id"] = mapping[old]
    for element in root.iter():
        for key, value in list(element.attrib.items()):
            for old, new in mapping.items():
                value = value.replace(f"#{old}", f"#{new}").replace(f"url(#{old})", f"url(#{new})")
            element.attrib[key] = value


def text_elements(root: ET.Element):
    return [element for element in root.iter() if element.tag.endswith("text")]


def relabel(root: ET.Element, old_labels: list[str], new_labels: list[str]) -> None:
    found = []
    for element in text_elements(root):
        value = (element.text or "").strip()
        if value in old_labels:
            found.append(element)
    if len(found) != len(new_labels):
        raise RuntimeError(f"Expected {len(new_labels)} panel labels; found {len(found)}")
    for element, label in zip(found, new_labels):
        element.text = f"({label})"


def replace_exact_text(root: ET.Element, replacements: dict[str, str]) -> None:
    remaining = set(replacements)
    for element in text_elements(root):
        value = (element.text or "").strip()
        if value in replacements:
            element.text = replacements[value]
            remaining.remove(value)
    if remaining:
        raise RuntimeError(f"Source annotation(s) not found: {sorted(remaining)}")


def build(destination: Path) -> dict:
    sub_root = ET.parse(SUB).getroot()
    sup_root = ET.parse(SUP).getroot()
    relabel(sub_root, list("abcdef"), list("abcdef"))
    relabel(sup_root, [f"({letter})" for letter in "abcdef"], list("ghijkl"))
    replace_exact_text(sub_root, {
        "T2000_0000 · pq_etaaware": "M=0.9266, η=0.8623, α=0.3243",
        "HM2_NEUTRAL2": "η-aware (p,q) representation",
        "T2000_0001 · pQscaled": "M=0.3937, η=0.1512, α=0.1390",
        "VLOW_MOD_QSCALED": "scaled-derivative representation",
        "T2000_0002 · pq_legacy": "M=0.2293, η=0.5953, α=0.5794 · legacy (p,q)",
        "HIGH_LOWM_COMPACTY": "legacy direct representation",
        "P3 PINN modes and sealed TEST references for the three modal families": "",
    })
    prefix_ids(sub_root, "sub")
    prefix_ids(sup_root, "sup")
    sub_w, sub_h = size(sub_root)
    sup_w, sup_h = size(sup_root)
    target_h = max(sub_h, sup_h)
    sub_scale = target_h / sub_h
    sup_scale = target_h / sup_h
    gap = 62.0
    side = 32.0
    heading = 38.0
    total_w = side * 2 + sub_w * sub_scale + gap + sup_w * sup_scale
    total_h = side * 2 + heading + target_h
    canvas = ET.Element(f"{{{NS}}}svg", {
        "width": "7.5in",
        "height": f"{7.5 * total_h / total_w:.5f}in",
        "viewBox": f"0 0 {total_w:.6f} {total_h:.6f}",
        "version": "1.1",
    })
    ET.SubElement(canvas, f"{{{NS}}}rect", {"width": str(total_w), "height": str(total_h), "fill": "white"})
    headings = [
        (side, "Subsonic — pressure and transverse velocity"),
        (side + sub_w * sub_scale + gap, "Supersonic — pressure and physical pressure derivative"),
    ]
    for xpos, value in headings:
        element = ET.SubElement(canvas, f"{{{NS}}}text", {
            "x": f"{xpos:.6f}", "y": f"{side + 25:.6f}",
            "font-family": "DejaVu Sans", "font-size": "22", "font-weight": "bold", "fill": "#111111",
        })
        element.text = value
    xpos = side
    for root, width, height, scale_factor in ((sub_root, sub_w, sub_h, sub_scale), (sup_root, sup_w, sup_h, sup_scale)):
        nested = ET.SubElement(canvas, f"{{{NS}}}svg", {
            "x": f"{xpos:.6f}", "y": f"{side + heading:.6f}",
            "width": f"{width * scale_factor:.6f}", "height": f"{height * scale_factor:.6f}",
            "viewBox": f"0 0 {width:.6f} {height:.6f}", "preserveAspectRatio": "xMidYMin meet",
        })
        for child in list(root):
            nested.append(copy.deepcopy(child))
        xpos += width * scale_factor + gap
    destination.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(canvas).write(destination, encoding="utf-8", xml_declaration=True)
    pdf = destination.with_suffix(".pdf")
    png = destination.with_suffix(".png")
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(pdf), str(destination)], check=True)
    subprocess.run(["rsvg-convert", "-f", "png", "-d", "320", "-p", "320", "-o", str(png), str(destination)], check=True)
    subprocess.run(["sips", "--setProperty", "dpiWidth", "320", "--setProperty", "dpiHeight", "320", str(png)], check=True, stdout=subprocess.DEVNULL)
    return {"svg": destination, "pdf": pdf, "png": png}


def update_registry() -> int:
    """Synchronize hashes for the active composed figure only."""
    registry = ROOT / "data/figure_sources/figure_provenance_registry.csv"
    with registry.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    updated = 0
    for row in rows:
        extension = row["output_format"]
        if row["figure_name"] == "manuscript_complex_eigenmode_reconstruction":
            source = OUTPUTS[0].with_suffix(f".{extension}")
            output = ROOT / row["output_path"]
            row["source_asset_path"] = source.relative_to(ROOT).as_posix()
            row["source_sha256"] = sha256(source)
            row["output_sha256"] = sha256(output)
            row["generation_script"] = "scripts/figure_generation/compose_complex_eigenmode_publication.py"
            row["regeneration_status"] = "deterministic_composition_from_validated_source_svgs"
            row["publication_title_status"] = "verified_no_general_title"
            row["materialization_method"] = "byte_identical_copy_from_authoritative_composition"
            updated += 1
        elif row["figure_name"] == "complex_eigenmode_reconstruction":
            # These six rows are the retained supersonic-only F04, not the new
            # cross-regime manuscript composition.
            source = ROOT / f"supersonic/provenance/historical_figure_tree/article/main/F04/F04_PUBLICATION.{extension}"
            output = ROOT / row["output_path"]
            row["source_asset_path"] = source.relative_to(ROOT).as_posix()
            row["source_sha256"] = sha256(source)
            row["output_sha256"] = sha256(output)
            updated += 1
    temporary = registry.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, registry)
    return updated


def main() -> None:
    staging = Path("/private/tmp/article_kh_complex_eigenmode_final")
    staged = build(staging / "complex_eigenmode_reconstruction.svg")
    for stem in OUTPUTS:
        stem.parent.mkdir(parents=True, exist_ok=True)
        for extension, source in staged.items():
            shutil.copy2(source, stem.with_suffix(f".{extension}"))
    manifest = {
        "status": "PASS",
        "scientific_computation_performed": False,
        "panel_mapping": {
            "a-b": "subsonic M=0.9266, eta=0.8623, alpha=0.3243; pressure and transverse velocity; eta-aware (p,q)",
            "c-d": "subsonic M=0.3937, eta=0.1512, alpha=0.1390; pressure and transverse velocity; scaled derivative",
            "e-f": "subsonic M=0.2293, eta=0.5953, alpha=0.5794; pressure and transverse velocity; legacy (p,q)",
            "g-h": "supersonic typical Riccati case M=1.325, alpha=0.244446279; pressure and physical p_y",
            "i-j": "supersonic difficult Riccati case M=1.025, alpha=0.05; derivative overlap 0.6521129 retained",
            "k-l": "supersonic direct p_scaled case M=1.0, alpha=0.062299268; pressure and physical p_y",
        },
        "alignment": {
            "subsonic": "weighted complex least-squares factor from pressure on |y|<=12 and |p_ref|>=0.02 max|p_ref|; same factor applied to p and q before transverse-velocity reconstruction",
            "supersonic": "one complex pressure-derived factor per target, applied unchanged to pressure and physical dp/dy",
        },
        "display_normalization": "The composition preserves archived plotted amplitudes; it does not assert an additional max-amplitude-one normalization.",
        "sources": [{"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)} for path in (SUB, SUP)],
        "outputs": [{"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)} for stem in OUTPUTS for path in (stem.with_suffix('.pdf'), stem.with_suffix('.png'), stem.with_suffix('.svg'))],
    }
    manifest_path = ROOT / "data/figure_sources/complex_eigenmode_composition_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"complex_eigenmode_registry_rows={update_registry()}")
    print("complex_eigenmode_composition=PASS")


if __name__ == "__main__":
    main()
