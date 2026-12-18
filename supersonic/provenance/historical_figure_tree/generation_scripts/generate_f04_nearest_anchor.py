#!/usr/bin/env python3
"""Render nearest-anchor F04 through the unchanged historical visual code."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RELEASE = ROOT / "09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1"
CANONICAL = ROOT / "09_ARTICLE_ASSETS/NEAREST_ANCHOR_RELEASE_V1"
HISTORICAL = ROOT / "09_ARTICLE_ASSETS/GENERATION_SCRIPTS/generate_f04_complex_eigenmodes.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def load_module():
    spec = importlib.util.spec_from_file_location("f04_historical_renderer", HISTORICAL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {HISTORICAL}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    mod = load_module()
    mod.SCRIPT = Path(__file__).resolve()
    mod.ASSETS = RELEASE
    mod.F04 = RELEASE / "FIGURES/F04"
    mod.DATA = mod.F04 / "data"
    mod.STYLE_PATH = ROOT / "09_ARTICLE_ASSETS/FIGURE_STYLE.json"
    mod.STYLE = json.loads(mod.STYLE_PATH.read_text(encoding="utf-8"))
    mod.REPRO_PATH = mod.DATA / "F04_REPRODUCTION_CHECKS.json"
    mod.ORDER = [252, 13, 250]
    mod.ROLE_LABELS = {252: "Typical case", 13: "Difficult case", 250: "Direct model"}
    mod.REPRESENTATION_LABELS = {252: "Riccati", 13: "Riccati", 250: "direct p_scaled"}
    mod.PNG_DPI = int(mod.STYLE["export"]["png_dpi"])
    mod.main()

    caption_path = mod.F04 / "F04_CAPTION.md"
    caption_path.write_text(
        "# F04 caption\n\n"
        "Classical and neural complex pressure eigenmodes at three coordinates selected deterministically "
        "from the nearest-anchor REFERENCE atlas before curve inspection: a typical joint-success case, "
        "a deliberately difficult derivative-overlap case, and the direct-pressure representation. Solid "
        "and dotted black curves show the real and imaginary parts of the classical pressure or physical "
        "derivative; dashed and dash-dotted magenta curves show the corresponding neural fields. A single "
        "least-squares complex factor, determined from pressure on the frozen S8 mask, is applied unchanged "
        "to both predicted pressure and derivative. The difficult case is selected by the lowest derivative "
        "overlap among S5-pass modal failures and is therefore not typical.\n\n"
        "## Interpretation limits\n\n"
        "- The three coordinates were selected by the historical rules before viewing the reconstructed curves.\n"
        "- The examples characterize the fixed REFERENCE atlas and do not establish global branch accuracy.\n"
        "- The difficult case lies at M = 1 and is an intentionally adverse derivative example.\n"
        "- PINN_02 predicts pressure and physical derivative directly; it does not produce Riccati fields.\n"
        "- The S8 mask contains all 241 common-grid points for each displayed case.\n",
        encoding="utf-8",
    )

    # Replace historical source pointers in the copied rendering function by
    # the actual nearest-anchor sources used in this independent release.
    manifest_path = mod.F04 / "F04_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_paths = [
        CANONICAL / "POINTWISE_REFERENCE_2000.csv",
        CANONICAL / "ROUTING_2000.csv",
        CANONICAL / "MODEL_REGISTRY.csv",
        mod.REPRO_PATH,
    ]
    for target_id in mod.ORDER:
        source_paths.extend([
            mod.DATA / f"F04_TARGET_{target_id:04d}_FIELDS.npz",
            mod.DATA / f"F04_TARGET_{target_id:04d}_FIELDS.csv",
            mod.DATA / f"F04_TARGET_{target_id:04d}_METADATA.json",
        ])
    manifest["sources"] = [{"path": rel(path), "sha256": sha256(path)} for path in source_paths]
    manifest["generator"] = {"path": rel(Path(__file__)), "sha256": sha256(Path(__file__))}
    exporter = RELEASE / "GENERATION_SCRIPTS/export_f04_nearest_anchor_fields.py"
    manifest["inference_exporter"] = {"path": rel(exporter), "sha256": sha256(exporter)}
    manifest["selection_protocol"] = (
        "Historical deterministic rules reapplied to the nearest-anchor REFERENCE table before curve inspection"
    )
    manifest["caption"] = {"path": rel(caption_path), "sha256": sha256(caption_path)}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    validation_path = mod.F04 / "F04_VALIDATION.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    validation["source_hashes_verified"] = all(
        sha256(ROOT / item["path"]) == item["sha256"] for item in manifest["sources"]
    )
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
