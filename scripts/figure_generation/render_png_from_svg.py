#!/usr/bin/env python3
"""Render active vector SVG figures to genuine 360 dpi PNG exports."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
COLLECTIONS = (ROOT / "figures", ROOT / "subsonic/figures", ROOT / "supersonic/figures", ROOT / "assets_article")


def render(svg: Path, png: Path, dpi: int = 360) -> None:
    renderer = shutil.which("rsvg-convert")
    metadata = shutil.which("sips")
    if renderer is None or metadata is None:
        raise RuntimeError("rsvg-convert and sips are required for deterministic 360 dpi PNG rendering")
    png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="article_kh_", suffix=".png", dir=png.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        subprocess.run(
            [renderer, "--format", "png", "--dpi-x", str(dpi), "--dpi-y", str(dpi), "--output", str(temporary), str(svg)],
            check=True,
        )
        subprocess.run(
            [metadata, "--setProperty", "dpiWidth", str(dpi), "--setProperty", "dpiHeight", str(dpi), str(temporary)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        os.replace(temporary, png)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpi", type=int, default=360)
    args = parser.parse_args()
    if args.dpi < 360:
        raise SystemExit("Publication PNG resolution must be at least 360 dpi")
    paths = sorted(svg for collection in COLLECTIONS for svg in collection.rglob("*.svg"))
    for svg in paths:
        render(svg, svg.with_suffix(".png"), args.dpi)
    print(f"rendered_png={len(paths)}")
    print(f"dpi={args.dpi}")


if __name__ == "__main__":
    main()
