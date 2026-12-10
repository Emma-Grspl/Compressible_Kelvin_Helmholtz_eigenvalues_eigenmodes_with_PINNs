#!/usr/bin/env python3
"""Build lightweight contact sheets from pre-rendered scientific figures."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_sheets(source: Path, destination: Path, per_sheet: int = 6) -> list[Path]:
    images = sorted(source.glob("*.png"))
    if not images:
        raise SystemExit(f"No PNG files found in {source}")

    destination.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = 760, 535
    cols, rows = 2, math.ceil(per_sheet / 2)
    title_font = _font(22, bold=True)
    label_font = _font(18, bold=True)
    outputs: list[Path] = []

    for page_index in range(math.ceil(len(images) / per_sheet)):
        subset = images[page_index * per_sheet:(page_index + 1) * per_sheet]
        canvas = Image.new("RGB", (cols * cell_w, 72 + rows * cell_h), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (30, 22),
            f"Scientific figure review - sheet {page_index + 1}",
            fill="#171717",
            font=title_font,
        )
        for offset, path in enumerate(subset):
            col, row = offset % cols, offset // cols
            x0, y0 = col * cell_w, 72 + row * cell_h
            draw.rounded_rectangle(
                (x0 + 14, y0 + 12, x0 + cell_w - 14, y0 + cell_h - 12),
                radius=12,
                fill="#f7f7f8",
                outline="#d7d7dc",
                width=2,
            )
            with Image.open(path) as source_image:
                preview = ImageOps.contain(source_image.convert("RGB"), (710, 440))
            px = x0 + (cell_w - preview.width) // 2
            py = y0 + 58 + (440 - preview.height) // 2
            canvas.paste(preview, (px, py))
            draw.text((x0 + 28, y0 + 24), path.stem, fill="#171717", font=label_font)

        output = destination / f"contact_sheet_{page_index + 1:02d}.png"
        canvas.save(output, optimize=True)
        outputs.append(output)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for output in build_sheets(args.source, args.destination):
        print(output)


if __name__ == "__main__":
    main()
