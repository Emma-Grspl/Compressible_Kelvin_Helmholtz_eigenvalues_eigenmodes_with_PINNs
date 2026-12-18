#!/usr/bin/env python3
"""Deterministic publication-asset materializer.

The registry points to frozen, validated release exports.  Materialization is a
byte-identical copy operation; it never retrains a network, runs shooting, or
regenerates a classical reference.  Original plotting implementations remain
preserved beside their release manifests for scientific provenance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data/figure_sources/figure_provenance_registry.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def selected(row: dict[str, str], scope: str, figure: str | None) -> bool:
    if figure and row["figure_name"] != figure:
        return False
    if scope == "all":
        return True
    if scope == "publication":
        return row["placement"] == "article-integration"
    if scope == "supplementary":
        return row["placement"] == "supplementary"
    return row["regime"] == scope


def render_png(svg: Path, png: Path) -> None:
    renderer = shutil.which("rsvg-convert")
    metadata = shutil.which("sips")
    if renderer is None or metadata is None:
        raise RuntimeError("rsvg-convert and sips are required to create 360 dpi PNG exports")
    subprocess.run([renderer, "--format", "png", "--dpi-x", "360", "--dpi-y", "360", "--output", str(png), str(svg)], check=True)
    subprocess.run([metadata, "--setProperty", "dpiWidth", "360", "--setProperty", "dpiHeight", "360", str(png)], check=True, stdout=subprocess.DEVNULL)


def materialize(scope: str, figure: str | None, verify_only: bool) -> tuple[int, int]:
    rows = list(csv.DictReader(REGISTRY.open(encoding="utf-8", newline="")))
    chosen = sorted(
        (row for row in rows if selected(row, scope, figure)),
        key=lambda row: (row["figure_name"], {"pdf": 0, "svg": 1, "png": 2}[row["output_format"]]),
    )
    if figure and not chosen:
        raise SystemExit(f"Unknown figure name: {figure}")
    copied = 0
    for row in chosen:
        source = ROOT / row["source_asset_path"]
        destination = ROOT / row["output_path"]
        if not source.is_file():
            raise FileNotFoundError(source)
        actual = sha256(source)
        if actual != row["source_sha256"]:
            raise RuntimeError(f"Source hash mismatch: {source}")
        if not verify_only:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if row["output_format"] == "png":
                render_png(destination.with_suffix(".svg"), destination)
            elif source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
            copied += 1
        if not destination.is_file():
            raise RuntimeError(f"Missing materialized output: {destination}")
        expected_output = row.get("output_sha256") or actual
        if sha256(destination) != expected_output:
            raise RuntimeError(f"Materialized output mismatch: {destination}")
    return len(chosen), copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("all", "subsonic", "supersonic", "cross-regime", "supplementary", "publication"), default="all")
    parser.add_argument("--figure", help="Descriptive figure name from the provenance registry")
    parser.add_argument("--verify-only", action="store_true", help="Check sources and outputs without writing")
    args = parser.parse_args()
    checked, copied = materialize(args.scope, args.figure, args.verify_only)
    print(f"verified_outputs={checked}")
    print(f"copied_outputs={copied}")


if __name__ == "__main__":
    main()
