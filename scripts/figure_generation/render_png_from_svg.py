#!/usr/bin/env python3
"""Render active vector SVG figures to genuine 360 dpi PNG exports."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from vector_export import PUBLICATION_DPI, render_png


ROOT = Path(__file__).resolve().parents[2]
COLLECTIONS = (ROOT / "figures", ROOT / "subsonic/figures", ROOT / "supersonic/figures", ROOT / "assets_article")


def render(svg: Path, png: Path, dpi: int = PUBLICATION_DPI) -> None:
    png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="article_kh_", suffix=".png", dir=png.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        render_png(svg, temporary, dpi=dpi)
        os.replace(temporary, png)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpi", type=int, default=PUBLICATION_DPI)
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
