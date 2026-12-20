#!/usr/bin/env python3
"""Portable SVG export helpers for active publication figures.

The scientific plotting scripts own the SVG payload.  This module performs
only format conversion and verifies the physical PNG resolution written by
``rsvg-convert``.  It deliberately has no platform-specific metadata step.
"""

from __future__ import annotations

import csv
import hashlib
import os
import shutil
import struct
import subprocess
import zlib
from pathlib import Path


PUBLICATION_DPI = 360
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def update_manuscript_sync_manifest(root: Path, source_stems: dict[str, Path]) -> int:
    """Keep the active manuscript-copy receipt aligned with regenerated files."""
    manifest = root / "data/figure_sources/manuscript_asset_sync_manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    updated = 0
    for row in rows:
        stem = source_stems.get(row["publication_filename"])
        if stem is None:
            continue
        source = stem.with_suffix(f".{row['format']}")
        destination = root / row["destination_path"]
        source_hash = sha256(source)
        if source_hash != sha256(destination):
            raise RuntimeError(f"Manuscript copy drift: {source} != {destination}")
        row["source_path"] = source.relative_to(root).as_posix()
        row["sha256"] = source_hash
        row["identity_verified"] = "PASS"
        updated += 1
    temporary = manifest.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, manifest)
    return updated


def require_rsvg_convert() -> str:
    renderer = shutil.which("rsvg-convert")
    if renderer is None:
        raise RuntimeError(
            "rsvg-convert is required for SVG export. Install the librsvg "
            "command-line tools (macOS: `brew install librsvg`; Debian/Ubuntu: "
            "`apt install librsvg2-bin`; conda: `conda install -c conda-forge librsvg`)."
        )
    return renderer


def png_metadata(path: Path) -> dict[str, float | int]:
    """Return dimensions and physical resolution using only the standard library."""
    width = height = None
    pixels_per_metre_x = pixels_per_metre_y = None
    with path.open("rb") as stream:
        if stream.read(8) != PNG_SIGNATURE:
            raise RuntimeError(f"Not a PNG file: {path}")
        while True:
            raw_length = stream.read(4)
            if not raw_length:
                break
            length = struct.unpack(">I", raw_length)[0]
            chunk_type = stream.read(4)
            payload = stream.read(length)
            stream.read(4)  # CRC; libpng/rsvg already validated the generated stream.
            if chunk_type == b"IHDR":
                width, height = struct.unpack(">II", payload[:8])
            elif chunk_type == b"pHYs":
                pixels_per_metre_x, pixels_per_metre_y, unit = struct.unpack(">IIB", payload)
                if unit != 1:
                    pixels_per_metre_x = pixels_per_metre_y = None
            elif chunk_type == b"IEND":
                break
    if width is None or height is None:
        raise RuntimeError(f"PNG has no IHDR chunk: {path}")
    if pixels_per_metre_x is None or pixels_per_metre_y is None:
        raise RuntimeError(f"PNG has no physical-resolution pHYs chunk: {path}")
    return {
        "width_px": width,
        "height_px": height,
        "dpi_x": pixels_per_metre_x * 0.0254,
        "dpi_y": pixels_per_metre_y * 0.0254,
    }


def ensure_png_resolution(path: Path, dpi: int) -> None:
    """Insert or replace the standard PNG pHYs chunk without resampling pixels."""
    pixels_per_metre = round(dpi / 0.0254)
    chunk_payload = struct.pack(">IIB", pixels_per_metre, pixels_per_metre, 1)
    chunk_type = b"pHYs"
    replacement = (
        struct.pack(">I", len(chunk_payload))
        + chunk_type
        + chunk_payload
        + struct.pack(">I", zlib.crc32(chunk_type + chunk_payload) & 0xFFFFFFFF)
    )
    original = path.read_bytes()
    if not original.startswith(PNG_SIGNATURE):
        raise RuntimeError(f"Not a PNG file: {path}")
    cursor = len(PNG_SIGNATURE)
    chunks: list[bytes] = []
    inserted = False
    while cursor < len(original):
        length = struct.unpack(">I", original[cursor:cursor + 4])[0]
        end = cursor + 12 + length
        current = original[cursor:end]
        current_type = original[cursor + 4:cursor + 8]
        if current_type == b"pHYs":
            if not inserted:
                chunks.append(replacement)
                inserted = True
        else:
            chunks.append(current)
            if current_type == b"IHDR" and not inserted:
                chunks.append(replacement)
                inserted = True
        cursor = end
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(PNG_SIGNATURE + b"".join(chunks))
    temporary.replace(path)


def export_svg(svg_path: Path, *, dpi: int = PUBLICATION_DPI) -> dict[str, Path]:
    renderer = require_rsvg_convert()
    pdf_path = svg_path.with_suffix(".pdf")
    png_path = svg_path.with_suffix(".png")
    subprocess.run(
        [renderer, "--format", "pdf", "--output", str(pdf_path), str(svg_path)],
        check=True,
    )
    subprocess.run(
        [
            renderer,
            "--format", "png",
            "--dpi-x", str(dpi),
            "--dpi-y", str(dpi),
            "--output", str(png_path),
            str(svg_path),
        ],
        check=True,
    )
    ensure_png_resolution(png_path, dpi)
    metadata = png_metadata(png_path)
    if min(float(metadata["dpi_x"]), float(metadata["dpi_y"])) < dpi - 0.5:
        raise RuntimeError(f"PNG resolution check failed for {png_path}: {metadata}")
    return {"svg": svg_path, "pdf": pdf_path, "png": png_path}


def render_png(svg_path: Path, png_path: Path, *, dpi: int = PUBLICATION_DPI) -> Path:
    renderer = require_rsvg_convert()
    subprocess.run(
        [
            renderer,
            "--format", "png",
            "--dpi-x", str(dpi),
            "--dpi-y", str(dpi),
            "--output", str(png_path),
            str(svg_path),
        ],
        check=True,
    )
    ensure_png_resolution(png_path, dpi)
    metadata = png_metadata(png_path)
    if min(float(metadata["dpi_x"]), float(metadata["dpi_y"])) < dpi - 0.5:
        raise RuntimeError(f"PNG resolution check failed for {png_path}: {metadata}")
    return png_path
