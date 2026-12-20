#!/usr/bin/env python3
"""Regenerate the four scientifically corrected figures without third-party Python.

The script reads only frozen CSV releases, writes a vector SVG, and delegates
PDF/PNG conversion to the already-installed ``rsvg-convert`` executable.  It
does not run inference, shooting, training, or classical reconstruction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from typing import Iterable

from vector_export import PUBLICATION_DPI, export_svg, update_manuscript_sync_manifest


ROOT = Path(__file__).resolve().parents[2]
SUB_C1 = ROOT / "subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210"
SUP = ROOT / "supersonic/provenance/historical_figure_tree/historical/NEAREST_ANCHOR_RELEASE_V1"

BLACK = "#111111"
GRAY = "#8C96A0"
GRID = "#D9DDE2"
SUB_DIRECT = "#D94F91"
SUB_SEEDED = "#D94F91"
SUP_DIRECT = "#2878B5"
FAIL = "#D62728"
PASS = "#29934A"
RANDOM = "#D62728"
PURPLE = "#6F4E9C"
ORANGE = "#D98C10"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def truth(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SVG:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width / 200:.2f}in" height="{height / 200:.2f}in" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            '<style>text{font-family:"DejaVu Sans",Arial,sans-serif;fill:#111} .tick{font-size:14px}.label{font-size:18px}.title{font-size:20px;font-weight:600}.panel{font-size:22px;font-weight:700}</style>',
        ]

    def line(self, x1, y1, x2, y2, color=BLACK, width=1.5, dash=None, opacity=1.0):
        style = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}" opacity="{opacity}"{style}/>' )

    def rect(self, x, y, w, h, fill, stroke="none", width=1.0, opacity=1.0):
        self.parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" opacity="{opacity}"/>')

    def circle(self, x, y, r, fill, opacity=1.0, stroke="none"):
        self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" opacity="{opacity}" stroke="{stroke}"/>')

    def text(self, x, y, value, cls="tick", anchor="middle", rotate=None, fill=None):
        transform = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
        color = f' style="fill:{fill}"' if fill else ""
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" class="{cls}" text-anchor="{anchor}"{transform}{color}>{escape(str(value))}</text>')

    def polyline(self, points: Iterable[tuple[float, float]], color, width=2.2, opacity=1.0, dash=None):
        payload = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<polyline points="{payload}" fill="none" stroke="{color}" stroke-width="{width}" opacity="{opacity}" stroke-linejoin="round" stroke-linecap="round"{dashed}/>')

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.parts + ["</svg>"]) + "\n", encoding="utf-8")


def panel(svg: SVG, x: float, y: float, w: float, h: float, letter: str, title: str, xlabel: str = "", ylabel: str = ""):
    svg.text(x + 5, y - 16, f"({letter})", "panel", anchor="start")
    svg.text(x + w / 2, y - 16, title, "title")
    svg.line(x, y, x, y + h, width=1.8)
    svg.line(x, y + h, x + w, y + h, width=1.8)
    if xlabel:
        svg.text(x + w / 2, y + h + 47, xlabel, "label")
    if ylabel:
        svg.text(x - 58, y + h / 2, ylabel, "label", rotate=-90)


def scale(value: float, lo: float, hi: float, a: float, b: float) -> float:
    return a + (value - lo) * (b - a) / (hi - lo) if hi != lo else (a + b) / 2


def log_scale(value: float, lo: float, hi: float, a: float, b: float) -> float:
    return scale(math.log10(max(value, lo)), math.log10(lo), math.log10(hi), a, b)


def axes_ticks(svg: SVG, x, y, w, h, xticks, yticks, xlim, ylim, logx=False):
    for value, label in xticks:
        px = log_scale(value, xlim[0], xlim[1], x, x + w) if logx else scale(value, *xlim, x, x + w)
        svg.line(px, y + h, px, y + h + 7)
        svg.text(px, y + h + 25, label)
    for value, label in yticks:
        py = scale(value, *ylim, y + h, y)
        svg.line(x - 7, py, x, py)
        svg.line(x, py, x + w, py, color=GRID, width=0.8)
        svg.text(x - 12, py + 5, label, anchor="end")


def ecdf_points(values: list[float], x, y, w, h, lo, hi, max_points=450) -> list[tuple[float, float]]:
    values = sorted(value for value in values if value > 0 and math.isfinite(value))
    if not values:
        return []
    stride = max(1, len(values) // max_points)
    chosen = list(range(0, len(values), stride))
    if chosen[-1] != len(values) - 1:
        chosen.append(len(values) - 1)
    return [(log_scale(values[index], lo, hi, x, x + w), scale((index + 1) / len(values), 0, 1, y + h, y)) for index in chosen]


def export(svg_path: Path):
    export_svg(svg_path)


def method_figure(out: Path) -> list[Path]:
    sources = {
        "Direct PINN": SUB_C1 / "PINN_DIRECT_FROZEN_BY_POINT.csv",
        "PINN-seeded shooting": SUB_C1 / "PINN_SEEDED_SHOOTING_BY_POINT.csv",
        "Random shooting": SUB_C1 / "RANDOM_SEEDED_SHOOTING_BY_POINT.csv",
    }
    data = {name: rows(path) for name, path in sources.items()}
    expected = {"Direct PINN": (17878, 18000), "PINN-seeded shooting": (17991, 18000), "Random shooting": (4580, 6000)}
    for name, target in expected.items():
        actual = (sum(truth(row["joint_success"]) for row in data[name]), len(data[name]))
        if actual != target:
            raise RuntimeError(f"count drift: {name}: {actual}")
    colors = {"Direct PINN": SUB_DIRECT, "PINN-seeded shooting": SUB_SEEDED, "Random shooting": RANDOM}
    svg = SVG(1400, 650)
    x, y, w, h = 100, 90, 520, 430
    panel(svg, x, y, w, h, "a", "Frozen C1 joint-success populations", ylabel="Joint success (%)")
    axes_ticks(svg, x, y, w, h, [], [(80, "80"), (90, "90"), (100, "100")], (0, 1), (70, 101))
    for index, name in enumerate(sources):
        success, attempted = expected[name]
        rate = 100 * success / attempted
        bx = x + 65 + index * 165
        by = scale(rate, 70, 101, y + h, y)
        svg.rect(bx, by, 105, y + h - by, colors[name], stroke=BLACK, width=0.8)
        svg.text(bx + 52.5, by - 12, f"{success:,}/{attempted:,}")
        svg.text(bx + 52.5, y + h + 25, name, rotate=12)
    x2 = 800
    panel(svg, x2, y, w, h, "b", "Spectral error conditional on joint success", xlabel="|Δcᵢ|", ylabel="Empirical CDF")
    lo, hi = 1e-10, 1.0
    axes_ticks(svg, x2, y, w, h, [(1e-10, "10⁻¹⁰"), (1e-8, "10⁻⁸"), (1e-6, "10⁻⁶"), (1e-4, "10⁻⁴"), (1e-2, "10⁻²"), (1, "1")], [(0, "0"), (.5, "0.5"), (1, "1")], (lo, hi), (0, 1), logx=True)
    dashes = {"Direct PINN": None, "PINN-seeded shooting": "9 6", "Random shooting": "2 5"}
    for offset, name in enumerate(sources):
        values = [float(row["ci_abs_err"]) for row in data[name] if truth(row["joint_success"])]
        svg.polyline(ecdf_points(values, x2, y, w, h, lo, hi), colors[name], dash=dashes[name])
        svg.line(x2 + 25, y + 32 + 28 * offset, x2 + 68, y + 32 + 28 * offset, colors[name], width=3, dash=dashes[name])
        svg.text(x2 + 78, y + 38 + 28 * offset, f"{name} (n={len(values):,})", anchor="start")
    path = out / "method_success_and_spectral_error.svg"
    svg.save(path); export(path)
    return [path, path.with_suffix(".pdf"), path.with_suffix(".png")]


def transition_figure(out: Path) -> list[Path]:
    source = SUB_C1 / "P4_PAIRED_TRANSITIONS.csv"
    data = rows(source)
    total = next(row for row in data if row["config"] == "ALL9")
    if tuple(int(total[key]) for key in ("both", "direct_only", "shooting_only", "neither")) != (17878, 0, 113, 9):
        raise RuntimeError("paired transition drift")
    configs = sorted((row for row in data if "seed" in row["config"]), key=lambda row: (int(row["config"].split("_")[0][1:]), int(row["config"].split("seed")[1])))
    svg = SVG(1400, 650)
    x, y, w, h = 100, 90, 520, 430
    panel(svg, x, y, w, h, "a", "Aggregate paired outcomes", ylabel="Paired evaluations")
    categories = [("Both succeed", "both", SUB_DIRECT), ("Direct only", "direct_only", GRAY), ("PINN-seeded only", "shooting_only", SUB_SEEDED), ("Neither", "neither", FAIL)]
    axes_ticks(svg, x, y, w, h, [], [(0, "0"), (9000, "9k"), (18000, "18k")], (0, 1), (0, 18500))
    for index, (label, key, color) in enumerate(categories):
        value = int(total[key]); bx = x + 30 + index * 125; by = scale(value, 0, 18500, y + h, y)
        svg.rect(bx, by, 85, y + h - by, color, stroke=BLACK, width=.7)
        svg.text(bx + 42.5, by - 10, f"{value:,}")
        svg.text(bx + 42.5, y + h + 26, label, rotate=18)
    svg.text(x + w - 5, y + 30, "Direct: 17,878/18,000", anchor="end")
    svg.text(x + w - 5, y + 55, "PINN-seeded: 17,991/18,000", anchor="end")
    svg.text(x + w - 5, y + 80, "Net gain: +113", anchor="end")
    x2 = 800
    panel(svg, x2, y, w, h, "b", "Transitions by frozen configuration", ylabel="Targets")
    axes_ticks(svg, x2, y, w, h, [], [(0, "0"), (10, "10"), (20, "20")], (0, 1), (0, 25))
    for index, row in enumerate(configs):
        bx = x2 + 18 + index * 55
        gain = int(row["shooting_only"]); neither = int(row["neither"])
        svg.rect(bx, scale(gain, 0, 25, y + h, y), 30, y + h - scale(gain, 0, 25, y + h, y), SUB_SEEDED)
        if neither:
            top = scale(gain + neither, 0, 25, y + h, y)
            bottom = scale(gain, 0, 25, y + h, y)
            svg.rect(bx, top, 30, bottom - top, FAIL)
        svg.text(bx + 15, y + h + 25, row["config"].replace("_seed", "/"), rotate=45)
    svg.rect(x2 + 310, y + 18, 18, 12, SUB_SEEDED); svg.text(x2 + 335, y + 29, "PINN-seeded only", anchor="start")
    svg.rect(x2 + 310, y + 43, 18, 12, FAIL); svg.text(x2 + 335, y + 54, "Neither", anchor="start")
    svg.text(x2 + w / 2, 638, "Budget and seed", "label")
    path = out / "acceptance_rescoring_transitions.svg"
    svg.save(path); export(path)
    return [path, path.with_suffix(".pdf"), path.with_suffix(".png")]


def error_color(value: float, lo=1e-7, hi=1e-1) -> str:
    palette = ["#2D1155", "#482878", "#6A4C93", "#8D5A97", "#B56B89", "#D98265", "#F0A44B", "#F5D547"]
    fraction = min(1.0, max(0.0, (math.log10(max(value, lo)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))))
    return palette[min(len(palette) - 1, int(fraction * len(palette)))]


def map_panel(svg: SVG, data, key, x, y, w, h, letter, title):
    panel(svg, x, y, w, h, letter, title, xlabel="Mach number, M", ylabel="Wavenumber, α")
    axes_ticks(svg, x, y, w, h, [(1, "1.0"), (1.5, "1.5"), (2, "2.0")], [(.05, "0.05"), (.2, "0.20"), (.35, "0.35")], (.98, 2.02), (.04, .37))
    for row in data:
        svg.circle(scale(float(row["Mach"]), .98, 2.02, x, x + w), scale(float(row["alpha"]), .04, .37, y + h, y), 2.0, error_color(float(row[key])), opacity=.78)
    palette = ["#2D1155", "#482878", "#6A4C93", "#8D5A97", "#B56B89", "#D98265", "#F0A44B", "#F5D547"]
    key_x = x + w - 178
    for index, color in enumerate(palette):
        svg.rect(key_x + index * 18, y + 16, 18, 10, color)
    svg.text(key_x, y + 43, "10⁻⁷", anchor="start")
    svg.text(key_x + 144, y + 43, "10⁻¹", anchor="end")
    svg.text(key_x + 72, y + 61, "absolute error", anchor="middle")


def spectral_figure(out: Path) -> list[Path]:
    source = SUP / "POINTWISE_REFERENCE_2000.csv"
    data = rows(source)
    if (sum(int(row["s5_pass"]) for row in data), sum(int(row["modal_pass"]) for row in data), sum(int(row["joint_pass"]) for row in data)) != (1880, 1991, 1879):
        raise RuntimeError("nearest-anchor REFERENCE drift")
    svg = SVG(1500, 1080)
    map_panel(svg, data, "cr_abs_error", 95, 85, 570, 370, "a", "Absolute real phase-speed error")
    map_panel(svg, data, "ci_abs_error", 835, 85, 570, 370, "b", "Absolute imaginary phase-speed error")
    x, y, w, h = 95, 630, 570, 330
    panel(svg, x, y, w, h, "c", "Spectral error distributions (all 2,000 targets)", xlabel="Absolute error", ylabel="Empirical CDF")
    lo, hi = 1e-7, 1.0
    axes_ticks(svg, x, y, w, h, [(1e-6, "10⁻⁶"), (1e-4, "10⁻⁴"), (1e-2, "10⁻²"), (1, "1")], [(0, "0"), (.5, "0.5"), (1, "1")], (lo, hi), (0, 1), logx=True)
    for index, (key, label, color) in enumerate((("cr_abs_error", "|Δcᵣ|", PURPLE), ("ci_abs_error", "|Δcᵢ|", ORANGE), ("omega_i_abs_error", "|Δ(αcᵢ)|", SUP_DIRECT))):
        svg.polyline(ecdf_points([float(row[key]) for row in data], x, y, w, h, lo, hi), color)
        svg.line(x + 25, y + 30 + 26 * index, x + 65, y + 30 + 26 * index, color, width=3); svg.text(x + 75, y + 36 + 26 * index, label, anchor="start")
    x2 = 835
    panel(svg, x2, y, w, h, "d", "S5 spectral outcome map", xlabel="Mach number, M", ylabel="Wavenumber, α")
    axes_ticks(svg, x2, y, w, h, [(1, "1.0"), (1.5, "1.5"), (2, "2.0")], [(.05, "0.05"), (.2, "0.20"), (.35, "0.35")], (.98, 2.02), (.04, .37))
    for row in data:
        ok = int(row["s5_pass"]) == 1
        svg.circle(scale(float(row["Mach"]), .98, 2.02, x2, x2 + w), scale(float(row["alpha"]), .04, .37, y + h, y), 2.2 if ok else 4.2, PASS if ok else FAIL, opacity=.55 if ok else .95)
    svg.text(x2 + w - 5, y + 26, "Pass: 1,880 / 2,000", anchor="end"); svg.text(x2 + w - 5, y + 50, "Fail: 120 / 2,000", anchor="end")
    path = out / "spectral_prediction_accuracy.svg"
    svg.save(path); export(path)
    return [path, path.with_suffix(".pdf"), path.with_suffix(".png")]


def robustness_figure(out: Path) -> list[Path]:
    paths = {"REFERENCE": SUP / "POINTWISE_REFERENCE_2000.csv", "SEED_2345": SUP / "POINTWISE_SEED_2345_2000.csv", "SEED_3456": SUP / "POINTWISE_SEED_3456_2000.csv"}
    atlases = {name: rows(path) for name, path in paths.items()}
    expected = {"REFERENCE": 1879, "SEED_2345": 1837, "SEED_3456": 1886}
    for name, count in expected.items():
        if sum(int(row["joint_pass"]) for row in atlases[name]) != count:
            raise RuntimeError(f"joint count drift: {name}")
    maps = {name: {row["target_id"]: row for row in data} for name, data in atlases.items()}
    ids = sorted(maps["REFERENCE"], key=int)
    patterns = Counter("".join(maps[name][target]["joint_pass"] for name in paths) for target in ids)
    persistent = [maps["REFERENCE"][target] for target in ids if all(maps[name][target]["joint_pass"] == "0" for name in paths)]
    common_success = sum(all(maps[name][target]["joint_pass"] == "1" for name in paths) for target in ids)
    if (common_success, len(persistent)) != (1765, 69):
        raise RuntimeError("three-atlas common-count drift")
    svg = SVG(1500, 1080)
    x, y, w, h = 95, 85, 570, 370
    panel(svg, x, y, w, h, "a", "Three frozen atlas outcomes", ylabel="Success (%)")
    axes_ticks(svg, x, y, w, h, [], [(90, "90"), (95, "95"), (100, "100")], (0, 1), (88, 101))
    metrics = [("s5_pass", "S5"), ("modal_pass", "S8"), ("joint_pass", "Joint")]
    colors = [SUP_DIRECT, "#4E91C5", "#8BC0DE"]
    for atlas_index, (name, data) in enumerate(atlases.items()):
        for metric_index, (key, label) in enumerate(metrics):
            rate = 100 * sum(int(row[key]) for row in data) / len(data)
            bx = x + 45 + metric_index * 165 + atlas_index * 34
            by = scale(rate, 88, 101, y + h, y)
            svg.rect(bx, by, 28, y + h - by, colors[atlas_index])
            if atlas_index == 1: svg.text(bx, y + h + 24, label)
    for index, name in enumerate(atlases):
        svg.rect(x + 315, y + 18 + 24 * index, 18, 12, colors[index]); svg.text(x + 342, y + 29 + 24 * index, name.replace("SEED_", "seed "), anchor="start")
    x2 = 835
    panel(svg, x2, y, w, h, "b", "Local joint rates by routed expert")
    for expert in range(1, 18):
        for atlas_index, (name, data) in enumerate(atlases.items()):
            local = [row for row in data if row["parent"] == f"PINN_{expert:02d}"]
            rate = 100 * sum(int(row["joint_pass"]) for row in local) / len(local)
            shade = error_color(max(1e-7, (100 - rate) / 100), 1e-4, .4)
            cx = x2 + 100 + atlas_index * 145; cy = y + 12 + (expert - 1) * 20
            svg.rect(cx, cy, 138, 18, shade)
            svg.text(cx + 69, cy + 14, f"{sum(int(r['joint_pass']) for r in local)}/{len(local)}", fill="white" if rate >= 98 else BLACK)
        svg.text(x2 + 88, y + 27 + (expert - 1) * 20, f"P{expert:02d}", anchor="end")
    for index, name in enumerate(atlases): svg.text(x2 + 169 + index * 145, y + h + 24, name.replace("SEED_", "seed "))
    x, y, w, h = 95, 630, 570, 330
    panel(svg, x, y, w, h, "c", "Persistent joint failures (69)", xlabel="Mach number, M", ylabel="Wavenumber, α")
    axes_ticks(svg, x, y, w, h, [(1, "1.0"), (1.5, "1.5"), (2, "2.0")], [(.05, "0.05"), (.2, "0.20"), (.35, "0.35")], (.98, 2.02), (.04, .37))
    for row in atlases["REFERENCE"]:
        svg.circle(scale(float(row["Mach"]), .98, 2.02, x, x + w), scale(float(row["alpha"]), .04, .37, y + h, y), 1.6, GRID, opacity=.7)
    for row in persistent:
        svg.circle(scale(float(row["Mach"]), .98, 2.02, x, x + w), scale(float(row["alpha"]), .04, .37, y + h, y), 4.2, FAIL)
    x2 = 835
    panel(svg, x2, y, w, h, "d", "Joint outcome patterns", xlabel="REFERENCE / 2345 / 3456", ylabel="Targets (log scale)")
    ordered = sorted(patterns)
    maximum = max(patterns.values())
    for index, pattern in enumerate(ordered):
        value = patterns[pattern]; bx = x2 + 28 + index * 66
        top = log_scale(max(value, 1), 1, maximum, y + h, y + 20)
        svg.rect(bx, top, 42, y + h - top, PASS if pattern == "111" else FAIL if pattern == "000" else ORANGE)
        svg.text(bx + 21, top - 8, value); svg.text(bx + 21, y + h + 25, pattern, rotate=35)
    svg.text(x2 + w - 5, y + 28, "Common success: 1,765", anchor="end")
    path = out / "robustness_and_local_failure_structure.svg"
    svg.save(path); export(path)
    return [path, path.with_suffix(".pdf"), path.with_suffix(".png")]


BUILDERS = {
    "method_success_and_spectral_error": method_figure,
    "acceptance_rescoring_transitions": transition_figure,
    "spectral_prediction_accuracy": spectral_figure,
    "robustness_and_local_failure_structure": robustness_figure,
}

SOURCE_MAP = {
    "method_success_and_spectral_error": [SUB_C1 / "PINN_DIRECT_FROZEN_BY_POINT.csv", SUB_C1 / "PINN_SEEDED_SHOOTING_BY_POINT.csv", SUB_C1 / "RANDOM_SEEDED_SHOOTING_BY_POINT.csv"],
    "acceptance_rescoring_transitions": [SUB_C1 / "P4_PAIRED_TRANSITIONS.csv", SUB_C1 / "PINN_DIRECT_FROZEN_BY_POINT.csv", SUB_C1 / "PINN_SEEDED_SHOOTING_BY_POINT.csv"],
    "spectral_prediction_accuracy": [SUP / "POINTWISE_REFERENCE_2000.csv", SUP / "ROUTING_2000.csv"],
    "robustness_and_local_failure_structure": [SUP / "POINTWISE_REFERENCE_2000.csv", SUP / "POINTWISE_SEED_2345_2000.csv", SUP / "POINTWISE_SEED_3456_2000.csv", SUP / "ROUTING_2000.csv"],
}

ARTICLE_COPIES = {
    "method_success_and_spectral_error": ROOT / "assets_article/supplementary/section_s04_additional_comparisons_and_atlas_diagnostics/subsonic_method_success_and_spectral_error",
    "acceptance_rescoring_transitions": ROOT / "assets_article/supplementary/section_s04_additional_comparisons_and_atlas_diagnostics/subsonic_acceptance_rescoring_transitions",
    "spectral_prediction_accuracy": ROOT / "assets_article/supplementary/section_s02_supersonic_regime/supersonic_spectral_prediction_accuracy",
    "robustness_and_local_failure_structure": ROOT / "assets_article/supplementary/section_s02_supersonic_regime/supersonic_robustness_and_local_failure_structure",
}


def synchronize(output: Path, selected: list[str], manifest: dict) -> int:
    registry = ROOT / "data/figure_sources/figure_provenance_registry.csv"
    with registry.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        registry_rows = list(reader)
    copied = 0
    for row in registry_rows:
        name = row["figure_name"]
        if name not in selected:
            continue
        source = output / f"{name}.{row['output_format']}"
        destination = ROOT / row["output_path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        row["source_data_paths"] = ";".join(path.relative_to(ROOT).as_posix() for path in SOURCE_MAP[name])
        row["generation_script"] = "scripts/figure_generation/regenerate_critical_figures_svg.py"
        row["style_configuration"] = "scripts/figure_generation/kh_publication_style.py"
        row["regeneration_status"] = "genuinely_regenerated_from_frozen_validated_sources"
        row["publication_title_status"] = "verified_no_general_title"
        row["output_sha256"] = sha256(destination)
        row["materialization_method"] = "byte_identical_copy_from_authoritative_regenerated_output"
        copied += 1
    temporary = registry.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader(); writer.writerows(registry_rows)
    os.replace(temporary, registry)
    for name in selected:
        stem = ARTICLE_COPIES[name]
        stem.parent.mkdir(parents=True, exist_ok=True)
        for extension in ("pdf", "png", "svg"):
            shutil.copy2(output / f"{name}.{extension}", stem.with_suffix(f".{extension}"))
            copied += 1
    active_sources = {
        "method_success_and_spectral_error": ROOT / "subsonic/figures/main/method_success_and_spectral_error",
        "acceptance_rescoring_transitions": ROOT / "subsonic/figures/main/acceptance_rescoring_transitions",
        "spectral_prediction_accuracy": ROOT / "supersonic/figures/main/spectral_prediction_accuracy",
        "robustness_and_local_failure_structure": ROOT / "supersonic/figures/main/robustness_and_local_failure_structure",
    }
    update_manuscript_sync_manifest(
        ROOT,
        {ARTICLE_COPIES[name].name: active_sources[name] for name in selected},
    )
    manifest_path = ROOT / "data/figure_sources/critical_figure_corrections_manifest.json"
    manifest_path.write_text(json.dumps({**manifest, "synchronized_outputs": copied}, indent=2) + "\n", encoding="utf-8")
    return copied


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure", choices=sorted(BUILDERS), action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synchronize", action="store_true")
    args = parser.parse_args()
    selected = args.figure or list(BUILDERS)
    outputs = []
    for name in selected:
        outputs.extend(BUILDERS[name](args.output))
    sources = [SUB_C1 / name for name in ("PINN_DIRECT_FROZEN_BY_POINT.csv", "PINN_SEEDED_SHOOTING_BY_POINT.csv", "RANDOM_SEEDED_SHOOTING_BY_POINT.csv", "P4_PAIRED_TRANSITIONS.csv")]
    sources += [SUP / name for name in ("POINTWISE_REFERENCE_2000.csv", "POINTWISE_SEED_2345_2000.csv", "POINTWISE_SEED_3456_2000.csv", "ROUTING_2000.csv")]
    manifest = {
        "status": "PASS",
        "scientific_computation_performed": False,
        "figures": selected,
        "sources": [{"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)} for path in sources if path.exists()],
        "outputs": [
            {"path": path.relative_to(args.output).as_posix(), "sha256": sha256(path)}
            for path in outputs
        ],
        "export": {"svg": "native vector", "pdf": "rsvg-convert vector PDF", "png_dpi": PUBLICATION_DPI},
    }
    (args.output / "CRITICAL_FIGURES_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.synchronize:
        print(f"synchronized_outputs={synchronize(args.output, selected, manifest)}")
    print(f"generated_figures={len(selected)}")
    print(f"generated_exports={len(outputs)}")


if __name__ == "__main__":
    main()
