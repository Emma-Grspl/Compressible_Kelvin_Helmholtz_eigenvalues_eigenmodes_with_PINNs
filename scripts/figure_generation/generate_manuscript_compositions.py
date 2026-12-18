#!/usr/bin/env python3
"""Build manuscript compositions from frozen validated results only.

This program performs plotting and vector assembly only.  It never imports a
solver, a checkpoint, or a training implementation.  Figures 1, 3, 5 and 6
are drawn from frozen CSV/JSON releases.  Figures 2 and 4 assemble validated
publication SVGs while preserving their vector content.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image

from kh_publication_style import (
    FIGURE_DPI,
    FONT_FAMILY,
    LEGEND_FONT_SIZE,
    METHOD_STYLES,
    RC_PARAMS,
    SECONDARY_COLORS,
    apply_publication_style,
    export_publication_figure,
)


ROOT = Path(__file__).resolve().parents[2]
STAGING = Path("/private/tmp/article_kh_graphical_regeneration_staging_all/canonical")
DEFAULT_OUTPUT = ROOT / "figures/article"
DEFAULT_DATA = ROOT / "data/figure_sources/manuscript_compositions"

SUB_CLASSICAL = ROOT / (
    "subsonic/evaluation/uncertainty/jean_zay_final_run/"
    "CLASSICAL_CONTINUITY_V1/RESULTS/TEST_LOCAL_CONTINUITY_2000.csv"
)
SUP_CLASSICAL = ROOT / "supersonic/provenance/historical_figure_tree/data/F01/F01_FIX1_PLOTTED_DATA.csv"
SUB_CANONICAL = ROOT / (
    "subsonic/experiments/results/p3/atlas_campaign_snapshots/releases/"
    "C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/"
    "C50_N720_SPECTRAL_MODAL_FULL_01/final_evaluation/SEALED_RESULTS.csv"
)
SUP_CANONICAL = ROOT / (
    "supersonic/provenance/historical_figure_tree/historical/"
    "NEAREST_ANCHOR_RELEASE_V1/POINTWISE_REFERENCE_2000.csv"
)
DIRECT_SUMMARY = ROOT / "documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/SUMMARY.csv"
PINN_SUMMARY = ROOT / "documentation/complementary_scientific_validation/KH_P2_PINN_SCORING_V1/SUMMARY.csv"
CLASSIC_SUMMARY = ROOT / "documentation/complementary_scientific_validation/KH_P2_CLASSIC_SCORING_V1/SUMMARY_ALL_METHODS.csv"
DIRECT_POINTWISE = ROOT / "documentation/complementary_scientific_validation/KH_P2_DIRECT_SCORING_V1/P2_DIRECT_POINTWISE_12000.csv"
PINN_TIMINGS = ROOT / "documentation/complementary_scientific_validation/KH_P2_PINN_SCORING_V1/TIMINGS.csv"
CLASSIC_TIMINGS = ROOT / "documentation/complementary_scientific_validation/KH_P2_CLASSIC_SCORING_V1/TIMINGS.csv"
RESOURCE_REPORT = ROOT / "documentation/complementary_scientific_validation/KH_P11_CLOSEOUT_V2/REPORT.json"
ABLATION_SUMMARY = ROOT / "documentation/complementary_scientific_validation/KH_P9_FINAL_SCORING_V1/SUMMARY.csv"
ABLATION_ERRORS = ROOT / "documentation/complementary_scientific_validation/KH_P9_FINAL_SCORING_V1/ERROR_STATISTICS.csv"

SUB_ATLAS_SVG = STAGING / "modal_representation_comparison.svg"
SUP_ATLAS_SVG = ROOT / "supersonic/figures/article/physics_informed_spectral_modal_atlas.svg"
SUB_MODE_SVG = STAGING / "three_family_eigenmode_comparison.svg"
SUP_MODE_SVG = STAGING / "complex_eigenmode_reconstruction.svg"

FIGURES = {
    "figure_01": "classical_spectral_landscapes_and_evaluation_supports",
    "figure_02": "subsonic_and_supersonic_atlas_geometry",
    "figure_03": "spectral_and_modal_accuracy_maps",
    "figure_04": "complex_eigenmode_reconstruction",
    "figure_05": "historical_and_independent_method_comparison",
    "figure_06": "computational_performance_comparison",
    "supp_s05_01": "physics_informed_vs_data_only_ablation",
}

SUB_COLOR = "#D94F91"
SUP_COLOR = "#2878B5"
FAIL_COLOR = "#D62728"
PASS_COLOR = "#29934A"
GRID_COLOR = "#D9DEE7"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def panel_label(axis, label: str) -> None:
    axis.text(-0.15, 1.08, f"({label})", transform=axis.transAxes, fontsize=22,
              fontweight="bold", va="top", ha="left")


def finish_figure(figure, stem: Path) -> list[Path]:
    figure.suptitle("")
    figure._suptitle = None
    outputs = export_publication_figure(figure, stem)
    plt.close(figure)
    return outputs


def _neutral_boundary(axis) -> None:
    mach = np.linspace(0.0, 0.999, 500)
    alpha = np.sqrt(1.0 - mach * mach)
    axis.plot(mach, alpha, color="white", linewidth=4.2, zorder=4)
    axis.plot(mach, alpha, color="#202124", linewidth=2.2, linestyle="--", zorder=5)


def _scatter_field(axis, frame, x: str, y: str, value: str, cmap: str, norm=None):
    artist = axis.scatter(frame[x], frame[y], c=frame[value], cmap=cmap, norm=norm,
                          s=24, linewidths=0, rasterized=False)
    axis.set_xlabel("Mach number, $M$")
    axis.set_ylabel("Wavenumber, $\\alpha$")
    axis.grid(color=GRID_COLOR, linewidth=0.7, alpha=0.45, zorder=0)
    return artist


def build_figure_01(output: Path, data_dir: Path) -> tuple[list[Path], list[Path]]:
    sub = pd.read_csv(SUB_CLASSICAL)
    sup = pd.read_csv(SUP_CLASSICAL)
    sub = sub.assign(alpha_ci=sub["alpha"] * sub["ci"])
    data_dir.mkdir(parents=True, exist_ok=True)
    sub[["point_id", "Mach", "eta", "alpha", "ci", "alpha_ci"]].to_csv(
        data_dir / "figure_01_subsonic_sampled_values.csv", index=False)
    sup[["target_id", "Mach", "alpha", "cr", "ci", "alpha_ci"]].to_csv(
        data_dir / "figure_01_supersonic_sampled_values.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(24, 13.5), constrained_layout=True)
    items = [
        (axes[0, 0], sub, "ci", "viridis", "$c_i$", "Subsonic imaginary phase speed"),
        (axes[0, 1], sub, "alpha_ci", "magma", "$\\alpha c_i$", "Subsonic temporal growth"),
        (axes[1, 0], sup, "cr", "coolwarm", "$c_r$", "Supersonic real phase speed"),
        (axes[1, 1], sup, "ci", "viridis", "$c_i$", "Supersonic imaginary phase speed"),
        (axes[1, 2], sup, "alpha_ci", "magma", "$\\alpha c_i$", "Supersonic temporal growth"),
    ]
    letters = iter("abdef")
    for axis, frame, value, cmap, cbar_label, title in items:
        sc = _scatter_field(axis, frame, "Mach", "alpha", value, cmap)
        axis.set_title(title)
        if frame is sub:
            _neutral_boundary(axis)
        cb = fig.colorbar(sc, ax=axis, shrink=0.88, pad=0.02)
        cb.set_label(cbar_label)
        panel_label(axis, next(letters))

    support = axes[0, 2]
    support.scatter(sub["Mach"], sub["eta"], s=23, color=SUB_COLOR, alpha=0.55,
                    linewidths=0)
    support.set(xlabel="Mach number, $M$", ylabel="Normalized wavenumber, $\\eta$",
                title="Subsonic sampled support")
    support.set_xlim(0, 1); support.set_ylim(0, 1)
    support.grid(color=GRID_COLOR, linewidth=0.7, alpha=0.45)
    support.text(0.04, 0.96, "$\\alpha=\\eta\\sqrt{1-M^2}$", transform=support.transAxes,
                 va="top", fontsize=18)
    panel_label(support, "c")

    for axis in axes[1]:
        axis.text(0.02, 0.02, "Blank regions: not sampled; no stability classification",
                  transform=axis.transAxes, fontsize=14, color="#50545A",
                  ha="left", va="bottom", bbox={"facecolor": "white", "alpha": 0.82,
                                                  "edgecolor": "none", "pad": 2.5})
    paths = finish_figure(fig, output / FIGURES["figure_01"])
    return paths, [SUB_CLASSICAL, SUP_CLASSICAL]


def _prefix_svg_ids(root: ET.Element, prefix: str) -> None:
    mapping = {}
    for element in root.iter():
        old = element.attrib.get("id")
        if old:
            mapping[old] = (
                f"legend_{prefix}_{old.removeprefix('legend_')}"
                if old.startswith("legend_") else f"{prefix}_{old}"
            )
            element.set("id", mapping[old])
    if not mapping:
        return
    pattern = re.compile(r"url\(#([^)]+)\)|^#(.+)$")
    for element in root.iter():
        for key, value in list(element.attrib.items()):
            def replace(match):
                old = match.group(1) or match.group(2)
                new = mapping.get(old, old)
                return f"url(#{new})" if match.group(1) else f"#{new}"
            element.set(key, pattern.sub(replace, value))
        if element.text and "url(#" in element.text:
            for old, new in mapping.items():
                element.text = element.text.replace(f"url(#{old})", f"url(#{new})")


def _svg_size(root: ET.Element) -> tuple[float, float]:
    viewbox = root.attrib.get("viewBox", "").split()
    if len(viewbox) == 4:
        return float(viewbox[2]), float(viewbox[3])
    def number(value: str) -> float:
        return float(re.sub(r"[^0-9.eE+-]", "", value))
    return number(root.attrib["width"]), number(root.attrib["height"])


def compose_svg(sources: list[tuple[Path, str]], destination: Path, *, gap: float = 52.0,
                orientation: str = "vertical") -> list[Path]:
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    parsed = []
    max_width = 0.0
    max_height = 0.0
    for index, (path, label) in enumerate(sources):
        root = ET.parse(path).getroot()
        _prefix_svg_ids(root, f"source{index + 1}")
        width, height = _svg_size(root)
        max_width = max(max_width, width)
        max_height = max(max_height, height)
        parsed.append((root, width, height, label))
    side = 34.0
    label_height = 34.0
    placements = []
    if orientation == "vertical":
        y = side
        for root, width, height, label in parsed:
            scale = max_width / width
            placements.append((root, width, height, label, side, y, scale))
            y += label_height + height * scale + gap
        total_width = max_width + 2 * side
        total_height = y - gap + side
    elif orientation == "horizontal":
        x = side
        for root, width, height, label in parsed:
            scale = max_height / height
            placements.append((root, width, height, label, x, side, scale))
            x += width * scale + gap
        total_width = x - gap + side
        total_height = side + label_height + max_height + side
    else:
        raise ValueError(f"Unsupported SVG composition orientation: {orientation}")
    ns = "http://www.w3.org/2000/svg"
    canvas = ET.Element(f"{{{ns}}}svg", {
        "width": f"{total_width:.6f}pt",
        "height": f"{total_height:.6f}pt",
        "viewBox": f"0 0 {total_width:.6f} {total_height:.6f}",
        "version": "1.1",
    })
    ET.SubElement(canvas, f"{{{ns}}}rect", {
        "x": "0", "y": "0", "width": f"{total_width:.6f}",
        "height": f"{total_height:.6f}", "fill": "white",
    })
    for root, width, height, label, xpos, ypos, scale in placements:
        text = ET.SubElement(canvas, f"{{{ns}}}text", {
            "x": f"{xpos:.6f}", "y": f"{ypos + 24:.6f}",
            "font-family": FONT_FAMILY, "font-size": "22", "font-weight": "bold",
            "fill": "#202124",
        })
        text.text = label
        nested = ET.SubElement(canvas, f"{{{ns}}}svg", {
            "x": f"{xpos:.6f}", "y": f"{ypos + label_height:.6f}",
            "width": f"{width * scale:.6f}", "height": f"{height * scale:.6f}",
            "viewBox": f"0 0 {width:.6f} {height:.6f}",
            "preserveAspectRatio": "xMidYMin meet",
        })
        for child in list(root):
            nested.append(child)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(canvas).write(destination, encoding="utf-8", xml_declaration=True)

    converter = shutil.which("rsvg-convert") or "/opt/homebrew/bin/rsvg-convert"
    pdf = destination.with_suffix(".pdf")
    png = destination.with_suffix(".png")
    subprocess.run([converter, "--format", "pdf", "--output", str(pdf), str(destination)], check=True)
    subprocess.run([converter, "--format", "png", "--dpi-x", str(FIGURE_DPI),
                    "--dpi-y", str(FIGURE_DPI), "--output", str(png), str(destination)], check=True)
    with Image.open(png) as image:
        image.save(png, dpi=(FIGURE_DPI, FIGURE_DPI))
    return [pdf, png, destination]


def build_figure_02(output: Path, data_dir: Path) -> tuple[list[Path], list[Path]]:
    paths = compose_svg(
        [(SUB_ATLAS_SVG, "Subsonic atlas: 50 charts and three modal representations"),
         (SUP_ATLAS_SVG, "Supersonic atlas: 17 charts, routing and training anchors")],
        output / f"{FIGURES['figure_02']}.svg", gap=66, orientation="horizontal",
    )
    return paths, [SUB_ATLAS_SVG, SUP_ATLAS_SVG]


def _log_bounds(*arrays) -> tuple[float, float]:
    positive = np.concatenate([np.asarray(a, dtype=float) for a in arrays])
    positive = positive[np.isfinite(positive) & (positive > 0)]
    return float(positive.min()), float(positive.max())


def build_figure_03(output: Path, data_dir: Path) -> tuple[list[Path], list[Path]]:
    sub = pd.read_csv(SUB_CANONICAL)
    sup = pd.read_csv(SUP_CANONICAL)
    sub_joint = sub["historical_six_threshold_pass"].astype(str).str.lower().isin(["true", "1"])
    if int(sub_joint.sum()) != 1984:
        raise RuntimeError("Unexpected subsonic canonical success count")
    if int(sup["joint_pass"].sum()) != 1879:
        raise RuntimeError("Unexpected supersonic canonical success count")
    data_dir.mkdir(parents=True, exist_ok=True)
    sub_export = sub[["test_id", "Mach", "eta", "ci_abs_err", "p_rel"]].copy()
    sub_export["joint_pass"] = sub_joint
    sub_export.to_csv(
        data_dir / "figure_03_subsonic_accuracy.csv", index=False)
    sup[["target_id", "Mach", "alpha", "ci_abs_error", "p_rel_l2", "joint_pass"]].to_csv(
        data_dir / "figure_03_supersonic_accuracy.csv", index=False)

    ci_min, ci_max = _log_bounds(sub["ci_abs_err"], sup["ci_abs_error"])
    p_min, p_max = _log_bounds(sub["p_rel"], sup["p_rel_l2"])
    norms = [LogNorm(ci_min, ci_max), LogNorm(p_min, p_max)]
    fig, axes = plt.subplots(2, 3, figsize=(23, 13), constrained_layout=True)
    regimes = [
        (sub, "Mach", "eta", "ci_abs_err", "p_rel", sub_joint, "Subsonic", "$\\eta$"),
        (sup, "Mach", "alpha", "ci_abs_error", "p_rel_l2", sup["joint_pass"].astype(bool), "Supersonic", "$\\alpha$"),
    ]
    letters = iter("abcdef")
    for row, (frame, x, y, ci, p, joint, regime, ylabel) in enumerate(regimes):
        for col, (metric, title, cmap, norm) in enumerate([
            (ci, "Absolute imaginary phase-speed error", "viridis", norms[0]),
            (p, "Relative pressure error", "magma", norms[1]),
        ]):
            axis = axes[row, col]
            sc = axis.scatter(frame[x], frame[y], c=frame[metric], cmap=cmap, norm=norm,
                              s=25, linewidths=0)
            axis.set_title(f"{regime}: {title}")
            axis.set_xlabel("Mach number, $M$"); axis.set_ylabel(ylabel)
            axis.grid(color=GRID_COLOR, linewidth=0.7, alpha=0.45)
            cb = fig.colorbar(sc, ax=axis, shrink=0.88, pad=0.02)
            cb.set_label("$|c_i^{\\mathrm{PINN}}-c_i^{\\mathrm{ref}}|$" if col == 0 else "$e_{\\hat p}^{\\mathrm{rel}}$")
            panel_label(axis, next(letters))
        axis = axes[row, 2]
        values = np.asarray(joint, dtype=int)
        cmap = ListedColormap([FAIL_COLOR, PASS_COLOR])
        joint_scatter = axis.scatter(frame[x], frame[y], c=values, cmap=cmap,
                                     norm=BoundaryNorm([-0.5, 0.5, 1.5], cmap.N),
                                     s=25, linewidths=0)
        count = int(values.sum())
        axis.set_title(f"{regime}: joint acceptance ({count}/{len(values)})")
        axis.set_xlabel("Mach number, $M$"); axis.set_ylabel(ylabel)
        axis.grid(color=GRID_COLOR, linewidth=0.7, alpha=0.45)
        cb = fig.colorbar(joint_scatter, ax=axis, ticks=[0, 1], shrink=0.88, pad=0.02)
        cb.ax.set_yticklabels(["Fail", "Pass"])
        panel_label(axis, next(letters))
    paths = finish_figure(fig, output / FIGURES["figure_03"])
    return paths, [SUB_CANONICAL, SUP_CANONICAL]


def build_figure_04(output: Path, data_dir: Path) -> tuple[list[Path], list[Path]]:
    paths = compose_svg(
        [(SUB_MODE_SVG, "Subsonic: three retained modal representations"),
         (SUP_MODE_SVG, "Supersonic: retained successful and derivative-failure examples")],
        output / f"{FIGURES['figure_04']}.svg", gap=70, orientation="horizontal",
    )
    return paths, [SUB_MODE_SVG, SUP_MODE_SVG]


def _select(frame, **criteria):
    subset = frame
    for key, value in criteria.items():
        subset = subset[subset[key].astype(str) == str(value)]
    if len(subset) != 1:
        raise RuntimeError(f"Expected one row for {criteria}, found {len(subset)}")
    return subset.iloc[0]


def _method_table() -> pd.DataFrame:
    direct = pd.read_csv(DIRECT_SUMMARY)
    pinn = pd.read_csv(PINN_SUMMARY)
    classic = pd.read_csv(CLASSIC_SUMMARY)
    historical = {
        "Direct PINN": {"subsonic": (17878, 18000), "supersonic": (5602, 6000)},
        "PINN-seeded": {"subsonic": (17991, 18000), "supersonic": (5847, 6000)},
        "Nearest anchor": {"subsonic": (17991, 18000), "supersonic": (5877, 6000)},
        "IDW": {"subsonic": (17991, 18000), "supersonic": (5754, 6000)},
        "Random": {"subsonic": (4580, 6000), "supersonic": (3079, 6000)},
    }
    independent = {}
    independent[("Direct PINN", "subsonic")] = (2979, 3000)
    r = _select(direct, population="scoring_primary", regime="supersonic", configuration="ALL")
    independent[("Direct PINN", "supersonic")] = (int(r.joint), int(r.n))
    for regime in ("subsonic", "supersonic"):
        r = _select(pinn, population="scoring_primary", regime=regime, configuration="ALL", threshold="canonical")
        independent[("PINN-seeded", regime)] = (int(r.joint), int(r.n))
    for method, label in (("nearest_anchor", "Nearest anchor"), ("idw", "IDW"), ("random", "Random")):
        for regime in ("subsonic", "supersonic"):
            r = _select(classic, population="scoring_primary", regime=regime, method=method,
                        configuration="ALL", threshold="canonical")
            independent[(label, regime)] = (int(r.joint), int(r.n))
    rows = []
    for population in ("Historical", "Independent"):
        for method in historical:
            for regime in ("subsonic", "supersonic"):
                joint, n = historical[method][regime] if population == "Historical" else independent[(method, regime)]
                rows.append({"population": population, "method": method, "regime": regime,
                             "joint": joint, "n": n, "rate_pct": 100 * joint / n})
    return pd.DataFrame(rows)


def build_figure_05(output: Path, data_dir: Path) -> tuple[list[Path], list[Path]]:
    table = _method_table()
    data_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(data_dir / "figure_05_method_comparison.csv", index=False)
    method_order = ["Direct PINN", "PINN-seeded", "Nearest anchor", "IDW", "Random"]
    colors = [METHOD_STYLES[k]["color"] for k in (
        "subsonic_direct_pinn", "subsonic_pinn_seeded_shooting",
        "nearest_anchor_shooting", "idw_seeded_shooting", "random_shooting")]
    fig, axes = plt.subplots(1, 2, figsize=(22, 8.5), constrained_layout=True, sharey=True)
    x = np.arange(len(method_order)); width = 0.36
    for panel, population in enumerate(("Historical", "Independent")):
        axis = axes[panel]
        for regime, offset, hatch in (("subsonic", -width / 2, ""), ("supersonic", width / 2, "//")):
            rates = []
            counts = []
            for method in method_order:
                row = _select(table, population=population, method=method, regime=regime)
                rates.append(float(row.rate_pct)); counts.append(f"{int(row.joint)}/{int(row.n)}")
            bars = axis.bar(x + offset, rates, width, color=colors, edgecolor="#202124",
                            linewidth=1.1, hatch=hatch)
            for bar, count in zip(bars, counts):
                axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.1, count,
                          ha="center", va="bottom", rotation=90, fontsize=12)
        axis.set_title(f"{population} evaluation", y=1.11)
        axis.set_xticks(x, method_order, rotation=18, ha="right")
        axis.set_ylim(0, 110)
        axis.set_ylabel("Joint success (%)")
        axis.grid(axis="y", color=GRID_COLOR, linewidth=0.9)
        panel_label(axis, "a" if panel == 0 else "b")
    fig.legend([Patch(facecolor="white", edgecolor="#202124"),
                Patch(facecolor="white", edgecolor="#202124", hatch="//")],
               ["Subsonic", "Supersonic"], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.04), frameon=False, fontsize=LEGEND_FONT_SIZE)
    paths = finish_figure(fig, output / FIGURES["figure_05"])
    return paths, [DIRECT_SUMMARY, PINN_SUMMARY, CLASSIC_SUMMARY]


def _timing_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    direct = pd.read_csv(DIRECT_POINTWISE)
    pinn = pd.read_csv(PINN_TIMINGS)
    classic = pd.read_csv(CLASSIC_TIMINGS)
    rows = []
    components = []
    for regime, configuration in (("subsonic", "N720_seed1234"), ("supersonic", "REFERENCE")):
        g = direct[(direct.regime == regime) & (direct.configuration == configuration)]
        rows.append({"regime": regime, "method": "Direct PINN", "n": len(g),
                     "mean_seconds": g.direct_seconds.mean()})
        components.append({"regime": regime, "method": "Direct PINN",
                           "spectral_or_root_seconds": g.spectral_seconds.mean() + g.route_seconds.mean(),
                           "modal_seconds": g.modal_seconds.mean()})
        r = _select(pinn, regime=regime, configuration="ALL", subset="all_attempts", metric="root_plus_modal")
        rows.append({"regime": regime, "method": "PINN-seeded", "n": int(r.n), "mean_seconds": float(r["mean"])})
        root = _select(pinn, regime=regime, configuration="ALL", subset="all_attempts", metric="root")
        modal = _select(pinn, regime=regime, configuration="ALL", subset="all_attempts", metric="modal")
        components.append({"regime": regime, "method": "PINN-seeded",
                           "spectral_or_root_seconds": float(root["mean"]), "modal_seconds": float(modal["mean"])})
        for source_method, label in (("nearest_anchor", "Nearest anchor"), ("idw", "IDW"), ("random", "Random")):
            total = _select(classic, regime=regime, method=source_method, configuration="ALL",
                            subset="all_attempts", metric="root_plus_modal")
            root = _select(classic, regime=regime, method=source_method, configuration="ALL",
                           subset="all_attempts", metric="root")
            modal = _select(classic, regime=regime, method=source_method, configuration="ALL",
                            subset="all_attempts", metric="modal")
            rows.append({"regime": regime, "method": label, "n": int(total.n), "mean_seconds": float(total["mean"])})
            components.append({"regime": regime, "method": label,
                               "spectral_or_root_seconds": float(root["mean"]), "modal_seconds": float(modal["mean"])})
    return pd.DataFrame(rows), pd.DataFrame(components)


def build_figure_06(output: Path, data_dir: Path) -> tuple[list[Path], list[Path]]:
    totals, components = _timing_table()
    resources = json.loads(RESOURCE_REPORT.read_text())
    data_dir.mkdir(parents=True, exist_ok=True)
    totals.to_csv(data_dir / "figure_06_online_timing_totals.csv", index=False)
    components.to_csv(data_dir / "figure_06_online_timing_components.csv", index=False)
    with (data_dir / "figure_06_offline_resource_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["regime", "training_gpu_h", "associated_cpu_h", "classical_generation_cpu_h", "classical_scope"])
        writer.writerow(["subsonic", resources["sub_gpu_hours"], resources["sub_training_cpu_allocated_hours"],
                         resources["sub_classical_completed_allocation_cpu_hours"], "720/720 labels"])
        writer.writerow(["supersonic", resources["sup_training_gpu_hours"], resources["sup_training_cpu_allocated_hours"],
                         resources["sup_classical_matched_cpu_hours"], "87/246 positively attributed profiles"])

    method_order = ["Direct PINN", "PINN-seeded", "Nearest anchor", "IDW", "Random"]
    style_keys = ["subsonic_direct_pinn", "subsonic_pinn_seeded_shooting",
                  "nearest_anchor_shooting", "idw_seeded_shooting", "random_shooting"]
    colors = [METHOD_STYLES[key]["color"] for key in style_keys]
    fig = plt.figure(figsize=(23, 14), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)
    ax_total = fig.add_subplot(grid[0, 0])
    ax_components = fig.add_subplot(grid[0, 1])
    ax_resources = fig.add_subplot(grid[1, :])
    x = np.arange(len(method_order)); width = 0.36
    for regime, offset, hatch in (("subsonic", -width / 2, ""), ("supersonic", width / 2, "//")):
        values = [float(_select(totals, regime=regime, method=m).mean_seconds) for m in method_order]
        bars = ax_total.bar(x + offset, values, width, color=colors, edgecolor="#202124",
                            linewidth=1.1, hatch=hatch)
        for bar, value in zip(bars, values):
            ax_total.text(bar.get_x() + bar.get_width()/2, value * 1.18, f"{value:.3g}",
                          ha="center", va="bottom", fontsize=13, rotation=90)
    ax_total.set_yscale("log")
    ax_total.set_xticks(x, method_order, rotation=18, ha="right")
    ax_total.set_ylabel("Mean recorded duration per attempt (s)")
    ax_total.set_title("Complete recorded online duration")
    ax_total.grid(axis="y", which="both", color=GRID_COLOR, linewidth=0.8)
    panel_label(ax_total, "a")

    component_order = [(regime, method) for method in method_order for regime in ("subsonic", "supersonic")]
    xpos = np.arange(len(component_order))
    root_values = [float(_select(components, regime=r, method=m).spectral_or_root_seconds) for r, m in component_order]
    modal_values = [float(_select(components, regime=r, method=m).modal_seconds) for r, m in component_order]
    bar_colors = [colors[method_order.index(m)] for _, m in component_order]
    hatches = ["" if r == "subsonic" else "//" for r, _ in component_order]
    bars1 = ax_components.bar(xpos, root_values, color=bar_colors, edgecolor="#202124", linewidth=1.0)
    bars2 = ax_components.bar(xpos, modal_values, bottom=root_values, color="white",
                              edgecolor=bar_colors, linewidth=2.0)
    for bar, hatch in zip(bars1, hatches): bar.set_hatch(hatch)
    for bar, hatch in zip(bars2, hatches): bar.set_hatch(hatch)
    ax_components.set_yscale("log")
    ax_components.set_xticks(xpos, ["Sub" if r == "subsonic" else "Sup" for r, _ in component_order], rotation=90)
    ax_components.set_xticklabels(
        [f"{m.replace(' anchor', '')}\n{'Sub' if r == 'subsonic' else 'Sup'}"
         for r, m in component_order], rotation=75, ha="right", fontsize=12)
    ax_components.set_ylabel("Mean component duration (s)")
    ax_components.set_title("Spectral search/inference and modal reconstruction")
    ax_components.grid(axis="y", which="both", color=GRID_COLOR, linewidth=0.8)
    ax_components.legend([Patch(facecolor="#707070"), Patch(facecolor="white", edgecolor="#707070")],
                         ["Routing + spectral inference / root search", "Modal reconstruction"],
                         loc="upper left", frameon=False, fontsize=LEGEND_FONT_SIZE)
    panel_label(ax_components, "b")

    labels = ["Training allocation\nGPU-h", "Associated allocation\nCPU-h", "Classical generation\nCPU-h"]
    subvals = [resources["sub_gpu_hours"], resources["sub_training_cpu_allocated_hours"],
               resources["sub_classical_completed_allocation_cpu_hours"]]
    supvals = [resources["sup_training_gpu_hours"], resources["sup_training_cpu_allocated_hours"],
               resources["sup_classical_matched_cpu_hours"]]
    xx = np.arange(3)
    ax_resources.bar(xx - 0.18, subvals, 0.36, color=SUB_COLOR, edgecolor="#202124", label="Subsonic")
    ax_resources.bar(xx + 0.18, supvals, 0.36, color=SUP_COLOR, edgecolor="#202124", hatch="//", label="Supersonic")
    ax_resources.set_yscale("log")
    ax_resources.set_xticks(xx, labels)
    ax_resources.set_ylabel("Documented allocation or attributed time (h)")
    ax_resources.set_title("Canonical offline resource accounting (CPU and GPU remain separate)")
    ax_resources.grid(axis="y", which="both", color=GRID_COLOR, linewidth=0.8)
    ax_resources.legend(loc="upper right", frameon=False, fontsize=LEGEND_FONT_SIZE)
    ax_resources.text(0.99, 0.73,
                      "Supersonic classical generation: 87/246 profiles positively attributed; 159 are not extrapolated.",
                      transform=ax_resources.transAxes, ha="right", va="top", fontsize=15,
                      bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none"})
    panel_label(ax_resources, "c")
    ax_total.legend([Patch(facecolor="white", edgecolor="#202124"),
                     Patch(facecolor="white", edgecolor="#202124", hatch="//")],
                    ["Subsonic", "Supersonic"], loc="upper left", ncol=1,
                    frameon=False, fontsize=LEGEND_FONT_SIZE)
    ax_total.text(0.02, 0.03, "Failed attempts included; shooting initialization generation excluded.",
                  transform=ax_total.transAxes, fontsize=14, ha="left", va="bottom",
                  bbox={"facecolor": "white", "alpha": 0.86, "edgecolor": "none"})
    paths = finish_figure(fig, output / FIGURES["figure_06"])
    return paths, [DIRECT_POINTWISE, PINN_TIMINGS, CLASSIC_TIMINGS, RESOURCE_REPORT]


def build_supp_s05_01(output: Path, data_dir: Path) -> tuple[list[Path], list[Path]]:
    """Plot the frozen paired physical-loss ablation without re-scoring it."""
    summary = pd.read_csv(ABLATION_SUMMARY)
    errors = pd.read_csv(ABLATION_ERRORS)
    selected = summary[
        (summary.population == "scoring_primary")
        & (summary.configuration == "ALL")
        & (summary.chart == "ALL")
        & (summary.threshold == "canonical")
    ].copy()
    if set(selected.regime) != {"subsonic", "supersonic"}:
        raise RuntimeError("Frozen physical-loss ablation aggregate is incomplete")
    expected = {
        "subsonic": (468, 459, 459),
        "supersonic": (725, 635, 471),
    }
    for regime, (n, pinn_joint, dataonly_joint) in expected.items():
        row = _select(selected, regime=regime)
        observed = (int(row.n), int(row.pinn_joint), int(row.dataonly_joint))
        if observed != (n, pinn_joint, dataonly_joint):
            raise RuntimeError(f"Unexpected {regime} ablation aggregate: {observed}")

    aggregate_errors = errors[
        (errors.population == "scoring_primary")
        & (errors.configuration == "ALL")
        & (errors.chart == "ALL")
        & (errors.metric.isin(["p_rel", "q_rel"]))
    ].copy()
    data_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(data_dir / "supp_s05_01_joint_and_paired_outcomes.csv", index=False)
    aggregate_errors.to_csv(data_dir / "supp_s05_01_modal_error_statistics.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(24, 8.5), constrained_layout=True)
    regime_order = ["subsonic", "supersonic"]
    labels = ["Subsonic\n468 pairs", "Supersonic\n725 pairs"]
    x = np.arange(2)
    width = 0.34
    pinn_rates = []
    data_rates = []
    for regime in regime_order:
        row = _select(selected, regime=regime)
        pinn_rates.append(100 * int(row.pinn_joint) / int(row.n))
        data_rates.append(100 * int(row.dataonly_joint) / int(row.n))
    axes[0].bar(x - width / 2, pinn_rates, width, color=PASS_COLOR,
                edgecolor="#202124", label="Physics-informed")
    axes[0].bar(x + width / 2, data_rates, width, color=SECONDARY_COLORS[0],
                edgecolor="#202124", hatch="//", label="Data-only")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 110)
    axes[0].set_ylabel("Joint success (%)")
    axes[0].set_title("Canonical joint acceptance")
    axes[0].grid(axis="y", color=GRID_COLOR)
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15),
                   ncol=2, fontsize=LEGEND_FONT_SIZE)
    panel_label(axes[0], "a")

    transition_names = ["Both", "PINN only", "Data-only only", "Neither"]
    transition_colors = [PASS_COLOR, SUB_COLOR, SECONDARY_COLORS[0], FAIL_COLOR]
    bottoms = np.zeros(2)
    for name, column, color in zip(
        transition_names, ["both", "pinn_only", "dataonly_only", "neither"], transition_colors
    ):
        values = np.asarray([int(_select(selected, regime=r)[column]) for r in regime_order])
        axes[1].bar(x, values, bottom=bottoms, color=color, edgecolor="#202124", label=name)
        bottoms += values
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Paired predictions")
    axes[1].set_title("Paired canonical outcomes")
    axes[1].grid(axis="y", color=GRID_COLOR)
    axes[1].legend(frameon=False, fontsize=LEGEND_FONT_SIZE, loc="upper left")
    panel_label(axes[1], "b")

    positions = np.arange(4)
    tick_labels = []
    pinn_values = []
    data_values = []
    for regime in regime_order:
        for metric, short in (("p_rel", "$e_p$"), ("q_rel", "$e_q$")):
            tick_labels.append(f"{regime[:3].title()} {short}")
            pinn_values.append(float(_select(aggregate_errors, regime=regime, metric=metric, model="pinn")["median"]))
            data_values.append(float(_select(aggregate_errors, regime=regime, metric=metric, model="dataonly")["median"]))
    axes[2].bar(positions - width / 2, pinn_values, width, color=PASS_COLOR, edgecolor="#202124")
    axes[2].bar(positions + width / 2, data_values, width, color=SECONDARY_COLORS[0],
                edgecolor="#202124", hatch="//")
    axes[2].set_yscale("log")
    axes[2].set_xticks(positions, tick_labels)
    axes[2].set_ylabel("Median relative modal error")
    axes[2].set_title("Pressure and derivative errors")
    axes[2].grid(axis="y", which="both", color=GRID_COLOR)
    axes[2].text(
        0.02, 0.97,
        "Selected experts only; data-only models retain architectural physical priors.",
        transform=axes[2].transAxes, fontsize=14, ha="left", va="top",
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
    )
    panel_label(axes[2], "c")
    paths = finish_figure(fig, output / FIGURES["supp_s05_01"])
    return paths, [ABLATION_SUMMARY, ABLATION_ERRORS]


BUILDERS = {
    "figure_01": build_figure_01,
    "figure_02": build_figure_02,
    "figure_03": build_figure_03,
    "figure_04": build_figure_04,
    "figure_05": build_figure_05,
    "figure_06": build_figure_06,
    "supp_s05_01": build_supp_s05_01,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=["all", *BUILDERS], default="all")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    apply_publication_style()
    mpl.rcParams.update(RC_PARAMS)
    selected = list(BUILDERS) if args.figure == "all" else [args.figure]
    records = []
    for identifier in selected:
        outputs, sources = BUILDERS[identifier](args.output_dir, args.data_dir)
        for output_path in outputs:
            records.append({
                "figure_id": identifier,
                "figure_name": FIGURES[identifier],
                "output_path": str(output_path.resolve()),
                "output_format": output_path.suffix.lstrip("."),
                "output_sha256": sha256(output_path),
                "source_paths": ";".join(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in sources),
                "source_sha256": ";".join(sha256(p) for p in sources),
                "generation_script": str(Path(__file__).resolve().relative_to(ROOT)),
                "style": "scripts/figure_generation/kh_publication_style.py",
            })
        print(f"generated={identifier}:{FIGURES[identifier]}")
    manifest = args.manifest or (args.data_dir / "MANUSCRIPT_COMPOSITION_GENERATION_MANIFEST.csv")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    print(f"manifest={manifest}")


if __name__ == "__main__":
    main()
