#!/usr/bin/env python3
"""Generate the C50/N720 modal-formulation map from the frozen release.

The script reads ATLAS.json and the 50 frozen expert configurations.  It does
not load checkpoints, route evaluation points, run a solver, or modify the
release.  Chart rectangles are transformed exactly from (M, eta) to
(M, alpha), with alpha = eta * sqrt(1 - M**2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RELEASE = (
    ROOT
    / "results/p3/atlas_campaign_snapshots/releases/"
    "C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"
)
ATLAS_PATH = RELEASE / "runs/C50_N720_SPECTRAL_MODAL_FULL_01/atlas/ATLAS.json"
CONFIG_DIR = RELEASE / "configs/experts"

MAIN_STEM = ROOT / "figures/main/p3_modal_formulations"
ARTICLE_STEM = ROOT / "figures/article/p3_modal_formulations_article"

FAMILY_ORDER = ("pq_etaaware", "pQscaled", "pq_legacy")
FAMILY_SPECS = {
    "pq_etaaware": {
        "name": "Subsonic-coordinate-enriched pressure–gradient representation",
        "short": "Subsonic-coordinate-enriched\npressure–gradient",
        "color": "#0072B2",  # Okabe-Ito blue
        "count": 24,
    },
    "pQscaled": {
        "name": "Wavenumber-scaled pressure–gradient representation",
        "short": "Wavenumber-scaled\npressure–gradient",
        "color": "#E69F00",  # Okabe-Ito orange
        "count": 17,
    },
    "pq_legacy": {
        "name": "Standard pressure–gradient representation",
        "short": "Standard\npressure–gradient",
        "color": "#7A4EAB",  # print-distinct purple
        "count": 9,
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.8,
            "axes.titlesize": 11.5,
            "axes.labelsize": 12.0,
            "legend.fontsize": 10.5,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D9DDE2",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.75,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def load_and_validate() -> tuple[dict, list[dict]]:
    atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))
    models = atlas.get("models", [])
    if len(models) != 50:
        raise RuntimeError(f"Expected 50 charts, found {len(models)}")

    chart_ids = [entry["chart"] for entry in models]
    if len(set(chart_ids)) != 50:
        raise RuntimeError("Chart identifiers are not unique")

    counts = Counter(entry["family"] for entry in models)
    expected = {family: spec["count"] for family, spec in FAMILY_SPECS.items()}
    if dict(counts) != expected:
        raise RuntimeError(f"Family counts differ: {dict(counts)} != {expected}")

    required = {"chart", "family", "mach_min", "mach_max", "eta_min", "eta_max"}
    for entry in models:
        missing = required - set(entry)
        if missing:
            raise RuntimeError(f"{entry.get('chart')}: missing ATLAS fields {sorted(missing)}")
        if entry["family"] not in FAMILY_SPECS:
            raise RuntimeError(f"{entry['chart']}: unknown family {entry['family']}")
        if not (0 < entry["mach_min"] < entry["mach_max"] < 1):
            raise RuntimeError(f"{entry['chart']}: invalid Mach interval")
        if not (0 < entry["eta_min"] < entry["eta_max"] <= 1):
            raise RuntimeError(f"{entry['chart']}: invalid eta interval")

        config_path = CONFIG_DIR / f"{entry['chart']}.json"
        if not config_path.is_file():
            raise RuntimeError(f"Missing frozen config: {config_path}")
        if sha256(config_path) != entry["config_sha256"]:
            raise RuntimeError(f"Config SHA256 mismatch for {entry['chart']}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["chart"] != entry["chart"] or config["family"] != entry["family"]:
            raise RuntimeError(f"Config identity mismatch for {entry['chart']}")
        for key in ("mach_min", "mach_max", "eta_min", "eta_max"):
            if not math.isclose(float(config["domain"][key]), float(entry[key]), abs_tol=0.0):
                raise RuntimeError(f"Domain mismatch for {entry['chart']}: {key}")

    return atlas, models


def chart_polygon(entry: dict, samples: int = 160) -> np.ndarray:
    """Return an exact sampled boundary after the (M, eta)->(M, alpha) map."""
    m_forward = np.linspace(entry["mach_min"], entry["mach_max"], samples)
    m_backward = m_forward[::-1]
    cutoff_forward = np.sqrt(np.clip(1.0 - m_forward**2, 0.0, None))
    cutoff_backward = np.sqrt(np.clip(1.0 - m_backward**2, 0.0, None))
    lower = np.column_stack((m_forward, entry["eta_min"] * cutoff_forward))
    upper = np.column_stack((m_backward, entry["eta_max"] * cutoff_backward))
    return np.vstack((lower, upper))


def draw_neutral_boundary(ax: plt.Axes, *, label: bool = False) -> None:
    mach = np.linspace(0.0, 0.999, 600)
    alpha = np.sqrt(np.clip(1.0 - mach**2, 0.0, None))
    ax.plot(
        mach,
        alpha,
        color="#111111",
        linestyle=(0, (5, 3)),
        linewidth=1.35,
        zorder=10,
        label="Neutral boundary" if label else None,
    )


def draw_chart(ax: plt.Axes, entry: dict, *, fill: bool) -> None:
    spec = FAMILY_SPECS[entry["family"]]
    polygon = Polygon(
        chart_polygon(entry),
        closed=True,
        facecolor=spec["color"] if fill else "none",
        edgecolor=spec["color"],
        alpha=0.10 if fill else 0.88,
        linewidth=0.95 if fill else 1.15,
        joinstyle="round",
        zorder=3,
    )
    ax.add_patch(polygon)


def format_axes(ax: plt.Axes, *, xlabel: bool = True, ylabel: bool = True) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_xlabel("Mach number, $M$" if xlabel else "")
    ax.set_ylabel("Wavenumber, $\\alpha$" if ylabel else "")
    ax.set_aspect("equal", adjustable="box")


def panel_label(ax: plt.Axes, text: str) -> None:
    ax.text(
        -0.10,
        1.025,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12.5,
        fontweight="bold",
        clip_on=False,
    )


def build_figure(models: list[dict], *, with_title: bool) -> plt.Figure:
    height = 8.15 if with_title else 7.75
    fig = plt.figure(figsize=(7.2, height))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.55, 1.0), hspace=0.38, wspace=0.28)

    main_ax = fig.add_subplot(grid[0, :])
    for entry in models:
        draw_chart(main_ax, entry, fill=False)
    draw_neutral_boundary(main_ax)
    # The lower panels repeat the Mach label; omitting it here prevents a
    # redundant label from colliding with their descriptive titles.
    format_axes(main_ax, xlabel=False)
    main_ax.set_title("All 50 overlapping chart domains", pad=7)
    panel_label(main_ax, "(a)")

    for index, family in enumerate(FAMILY_ORDER):
        ax = fig.add_subplot(grid[1, index])
        selected = [entry for entry in models if entry["family"] == family]
        for entry in selected:
            draw_chart(ax, entry, fill=True)
        draw_neutral_boundary(ax)
        format_axes(ax, xlabel=True, ylabel=index == 0)
        if index != 0:
            ax.tick_params(labelleft=False)
        spec = FAMILY_SPECS[family]
        ax.set_title(f"{spec['short']}\n({len(selected)} charts)", color=spec["color"], pad=6)
        panel_label(ax, f"({chr(ord('b') + index)})")

    handles = [
        Line2D(
            [0],
            [0],
            color=FAMILY_SPECS[family]["color"],
            linewidth=2.4,
            label=f"{FAMILY_SPECS[family]['name']} ({FAMILY_SPECS[family]['count']})",
        )
        for family in FAMILY_ORDER
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color="#111111",
            linestyle=(0, (5, 3)),
            linewidth=1.5,
            label=r"Neutral boundary, $\alpha=\sqrt{1-M^2}$",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=1,
        frameon=False,
        handlelength=3.0,
        labelspacing=0.55,
    )

    top = 0.925 if with_title else 0.950
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.205, top=top)
    if with_title:
        fig.suptitle(
            "P3 modal representations across the canonical C50/N720 atlas",
            fontsize=14.5,
            fontweight="bold",
            y=0.982,
        )
    return fig


def export(fig: plt.Figure, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = [stem.with_suffix(ext) for ext in (".pdf", ".svg", ".png")]
    fig.savefig(outputs[0])
    fig.savefig(outputs[1])
    fig.savefig(outputs[2], dpi=360)
    plt.close(fig)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    configure_style()
    atlas, models = load_and_validate()
    counts = Counter(entry["family"] for entry in models)
    print(f"ATLAS_SHA256={sha256(ATLAS_PATH)}")
    print(f"CAMPAIGN={atlas['campaign']}")
    print(f"CHARTS={len(models)}")
    for family in FAMILY_ORDER:
        print(f"{family}={counts[family]}")
    if args.validate_only:
        return

    outputs = []
    outputs.extend(export(build_figure(models, with_title=True), MAIN_STEM))
    outputs.extend(export(build_figure(models, with_title=False), ARTICLE_STEM))
    for output in outputs:
        print(output.relative_to(ROOT))


if __name__ == "__main__":
    main()
