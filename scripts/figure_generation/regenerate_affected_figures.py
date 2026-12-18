#!/usr/bin/env python3
"""Regenerate the legend-noncompliant publication figures from frozen data.

The historical generators and numerical products are read-only inputs.  Each
unique figure is drawn once, harmonized with the central publication style,
exported as PDF/SVG/PNG, and then copied byte-identically to every registered
active destination.  No training, shooting, reference reconstruction, or
scientific scoring campaign is performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.text import Text
from PIL import Image

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from scripts.figure_generation.kh_publication_style import (
    FIGURE_DPI,
    FONT_FAMILY,
    LEGEND_FONT_SIZE,
    METHOD_STYLES,
    RC_PARAMS,
    SECONDARY_COLORS,
    apply_publication_style,
    export_publication_figure,
)


ROOT = _REPOSITORY_ROOT
SUB = ROOT / "subsonic"
SUP = ROOT / "supersonic"
REGISTRY = ROOT / "data/figure_sources/figure_provenance_registry.csv"
MANIFEST = ROOT / "data/figure_sources/graphical_regeneration_manifest.json"
AUDIT = ROOT / "documentation/repository_restructuring/validation/publication_graphics_audit.json"
HIST_SUB = SUB / "provenance/historical_figure_tree/generation_scripts/generate_figures"
HIST_SUP = SUP / "provenance/historical_figure_tree/historical/GENERATION_SCRIPTS"
HIST_SUP_TREE = SUP / "provenance/historical_figure_tree"
HIST_RELEASES = ROOT / "documentation/historical_publication_releases/article_assets/releases"
SUB_C1 = SUB / "experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210"
SUP_NEAREST = HIST_SUP_TREE / "historical/NEAREST_ANCHOR_RELEASE_V1"

BLACK = METHOD_STYLES["classical_reference"]["color"]
SUB_COLOR = METHOD_STYLES["subsonic_direct_pinn"]["color"]
SUP_COLOR = METHOD_STYLES["supersonic_direct_pinn"]["color"]
IDW_COLOR = METHOD_STYLES["idw_initialization"]["color"]
NEAREST_COLOR = METHOD_STYLES["nearest_anchor_initialization"]["color"]
RANDOM_COLOR = METHOD_STYLES["random_initialization"]["color"]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _truth(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def _ecdf(axis: Any, values: Iterable[float], *, label: str, color: str) -> None:
    array = np.sort(np.asarray([value for value in values if np.isfinite(value) and value > 0], dtype=float))
    if not len(array):
        return
    axis.plot(array, np.arange(1, len(array) + 1) / len(array), label=label, color=color, lw=2.2)


def build_subsonic_method_figure() -> Figure:
    """Use the frozen C1 pointwise populations retained for publication."""
    paths = {
        "Direct PINN": SUB_C1 / "PINN_DIRECT_FROZEN_BY_POINT.csv",
        "PINN-seeded shooting": SUB_C1 / "PINN_SEEDED_SHOOTING_BY_POINT.csv",
        "Random shooting": SUB_C1 / "RANDOM_SEEDED_SHOOTING_BY_POINT.csv",
    }
    rows = {name: read_csv_rows(path) for name, path in paths.items()}
    expected = {
        "Direct PINN": (17878, 18000),
        "PINN-seeded shooting": (17991, 18000),
        "Random shooting": (4580, 6000),
    }
    for name, (successes, attempted) in expected.items():
        actual = sum(_truth(row["joint_success"]) for row in rows[name])
        if (actual, len(rows[name])) != (successes, attempted):
            raise RuntimeError(f"C1 count drift for {name}: {(actual, len(rows[name]))}")

    seeded_color = METHOD_STYLES["subsonic_pinn_seeded_shooting"]["color"]
    colors = [SUB_COLOR, seeded_color, RANDOM_COLOR]
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.4), constrained_layout=True)
    axes = axes.ravel()
    names = list(paths)
    rates = [100 * expected[name][0] / expected[name][1] for name in names]
    bars = axes[0].bar(np.arange(3), rates, color=colors, edgecolor=BLACK, linewidth=0.8)
    axes[0].set_xticks(np.arange(3), names, rotation=12, ha="right")
    axes[0].set_ylim(70, 101.5)
    axes[0].set_ylabel("Joint success (%)")
    axes[0].set_title("Frozen C1 joint-success populations")
    for bar, name, rate in zip(bars, names, rates):
        success, attempted = expected[name]
        axes[0].text(bar.get_x() + bar.get_width() / 2, rate + 0.6, f"{success:,}/{attempted:,}\n{rate:.2f}%", ha="center", va="bottom")

    selected = {
        "Direct PINN": [row for row in rows["Direct PINN"] if row["budget"] == "720" and row["seed"] == "2345"],
        "PINN-seeded shooting": [row for row in rows["PINN-seeded shooting"] if row["budget"] == "720" and row["seed"] == "2345"],
        "Random shooting": rows["Random shooting"],
    }
    for name, color in zip(names, colors):
        values = selected[name]
        axes[1].scatter([float(row["ci_ref"]) for row in values], [float(row["ci_pred"]) for row in values], s=10, alpha=0.22, color=color, edgecolors="none", label=name)
    lims = [float(row["ci_ref"]) for values in selected.values() for row in values]
    lo, hi = min(lims), max(lims)
    axes[1].plot([lo, hi], [lo, hi], color=BLACK, lw=1.6, label="Classical reference")
    axes[1].set(xlabel="Classical $c_i$", ylabel="Predicted $c_i$", title="Matched spectral predictions")
    axes[1].legend(frameon=False)

    for name, color in zip(names, colors):
        successful = [row for row in selected[name] if _truth(row["joint_success"])]
        _ecdf(axes[2], (float(row["ci_abs_err"]) for row in successful), label=f"{name} (joint-pass only, n={len(successful):,})", color=color)
    axes[2].set_xscale("log")
    axes[2].set(xlabel=r"$|c_i^{\mathrm{method}}-c_i^{\mathrm{classical}}|$", ylabel="Empirical CDF", title="Conditional spectral error")
    axes[2].legend(frameon=False)

    for method, color, marker in (("Direct PINN", SUB_COLOR, "o"), ("PINN-seeded shooting", seeded_color, "s")):
        grouped: dict[int, list[float]] = defaultdict(list)
        for row in rows[method]:
            grouped[int(row["budget"])].append(float(_truth(row["joint_success"])))
        budgets = sorted(grouped)
        axes[3].plot(budgets, [100 * np.mean(grouped[budget]) for budget in budgets], color=color, marker=marker, lw=2, label=method)
    axes[3].axhline(rates[2], color=RANDOM_COLOR, ls="--", lw=1.8, label="Random shooting pooled")
    axes[3].set(xticks=[680, 720, 800], xlabel="Anchor budget", ylabel="Joint success (%)", title="Budget-aggregated success")
    axes[3].legend(frameon=False)

    for label, axis in zip("abcd", axes):
        axis.text(-0.15, 1.06, f"({label})", transform=axis.transAxes, weight="bold", va="bottom")
    return fig


def build_subsonic_transition_figure() -> Figure:
    transitions = read_csv_rows(SUB_C1 / "P4_PAIRED_TRANSITIONS.csv")
    configurations = [row for row in transitions if row["config"] != "ALL9" and row["config"].startswith("N")]
    aggregate = next(row for row in transitions if row["config"] == "ALL9")
    observed = tuple(int(aggregate[key]) for key in ("both", "direct_only", "shooting_only", "neither"))
    if observed != (17878, 0, 113, 9):
        raise RuntimeError(f"C1 transition drift: {observed}")
    configurations.sort(key=lambda row: (int(row["config"].split("_")[0][1:]), int(row["config"].split("seed")[1])))
    labels = [row["config"].replace("_seed", "\nseed ") for row in configurations]
    categories = [("Both succeed", "both", SUB_COLOR), ("Direct only", "direct_only", "#8c96a0"), ("PINN-seeded only", "shooting_only", METHOD_STYLES["subsonic_pinn_seeded_shooting"]["color"]), ("Neither", "neither", "#c44e52")]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.4), constrained_layout=True)
    bottom = np.zeros(len(configurations))
    for label, key, color in categories:
        values = np.asarray([int(row[key]) for row in configurations])
        axes[0].bar(np.arange(len(values)), values, bottom=bottom, color=color, label=label)
        bottom += values
    axes[0].set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    axes[0].set(ylabel="Paired FIX1 targets", title="Frozen C1 paired outcomes by configuration")
    axes[0].legend(frameon=False, ncol=2)
    aggregate_values = [int(aggregate[key]) for _, key, _ in categories]
    bars = axes[1].bar(np.arange(4), aggregate_values, color=[color for _, _, color in categories])
    axes[1].set_xticks(np.arange(4), [label for label, _, _ in categories], rotation=20, ha="right")
    axes[1].set(ylabel="Paired evaluations", title="Aggregate over nine configurations")
    for bar, value in zip(bars, aggregate_values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 100, f"{value:,}", ha="center", va="bottom")
    axes[1].text(0.98, 0.94, "Direct: 17,878/18,000\nPINN-seeded: 17,991/18,000\nNet gain: +113", transform=axes[1].transAxes, ha="right", va="top")
    for label, axis in zip("ab", axes):
        axis.text(-0.14, 1.06, f"({label})", transform=axis.transAxes, weight="bold", va="bottom")
    return fig


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(path: Path, name: str, replacements: dict[str, str] | None = None) -> ModuleType:
    """Load a preserved implementation without editing it."""
    source = path.read_text(encoding="utf-8")
    for old, new in (replacements or {}).items():
        if old not in source:
            raise RuntimeError(f"Expected adapter token missing in {path}: {old}")
        source = source.replace(old, new)
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = ""
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def _set_artist_color(artist: Any, color: str) -> None:
    for method in ("set_color", "set_facecolor", "set_edgecolor", "set_markerfacecolor", "set_markeredgecolor"):
        if hasattr(artist, method):
            try:
                getattr(artist, method)(color)
            except (TypeError, ValueError):
                pass


def _axis_regime(axis: Any, figure_name: str) -> str:
    if figure_name.startswith("subsonic_") or figure_name in SUBSONIC_FIGURES:
        return "subsonic"
    if figure_name.startswith("supersonic_") or figure_name in SUPERSONIC_FIGURES:
        return "supersonic"
    text = " ".join([axis.get_title(), axis.get_xlabel(), axis.get_ylabel()]).lower()
    if "subsonic" in text:
        return "subsonic"
    if "supersonic" in text:
        return "supersonic"
    return "cross-regime"


def apply_semantic_colors(figure: Figure, figure_name: str) -> None:
    """Apply method colors through labelled artists without touching fields."""
    for axis in figure.axes:
        regime = _axis_regime(axis, figure_name)
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            lower = label.lower()
            color = None
            if "classical" in lower or "reference" in lower and "pinn" not in lower:
                color = BLACK
            elif "random" in lower:
                color = RANDOM_COLOR
            elif "nearest" in lower:
                color = NEAREST_COLOR
            elif "idw" in lower:
                color = IDW_COLOR
            elif "pinn" in lower or "neural" in lower or "seeded" in lower:
                color = SUB_COLOR if regime == "subsonic" else SUP_COLOR if regime == "supersonic" else None
            if color:
                _set_artist_color(handle, color)
        legend = axis.get_legend()
        if legend is not None:
            legend_handles = getattr(legend, "legend_handles", [])
            for handle, label in zip(legend_handles, labels):
                lower = label.lower()
                if "random" in lower:
                    _set_artist_color(handle, RANDOM_COLOR)
                elif "nearest" in lower:
                    _set_artist_color(handle, NEAREST_COLOR)
                elif "idw" in lower:
                    _set_artist_color(handle, IDW_COLOR)
                elif "classical" in lower or ("reference" in lower and "pinn" not in lower):
                    _set_artist_color(handle, BLACK)
                elif "pinn" in lower or "neural" in lower or "seeded" in lower:
                    if regime == "subsonic":
                        _set_artist_color(handle, SUB_COLOR)
                    elif regime == "supersonic":
                        _set_artist_color(handle, SUP_COLOR)


def harmonize_figure(figure: Figure, figure_name: str) -> Figure:
    """Apply typography and layout after a historical builder has drawn data."""
    apply_publication_style()
    title = getattr(figure, "_suptitle", None)
    if title is not None:
        title.remove()
        figure._suptitle = None

    width, height = figure.get_size_inches()
    # Dense historical layouts used 5.5--8 pt local legends.  Their physical
    # canvas must grow when the centralized 20 pt publication contract is
    # applied, otherwise the genuinely regenerated legend obscures data.
    dense_scales = {
        "pinn_assisted_classical_shooting": 2.80,
        "robustness_and_local_failure_structure": 2.60,
        "accuracy_and_computational_cost": 2.40,
        "complex_eigenmode_reconstruction": 2.20,
        "method_success_and_spectral_error": 2.00,
    }
    scale = dense_scales.get(figure_name, 1.65 if len(figure.axes) <= 8 else 1.80)
    figure.set_size_inches(max(width * scale, 8.0), max(height * scale, 5.0), forward=True)

    for axis in figure.axes:
        axis.xaxis.label.set_fontfamily(FONT_FAMILY)
        axis.yaxis.label.set_fontfamily(FONT_FAMILY)
        axis.xaxis.label.set_fontsize(RC_PARAMS["axes.labelsize"])
        axis.yaxis.label.set_fontsize(RC_PARAMS["axes.labelsize"])
        for heading in (axis._left_title, axis.title, axis._right_title):
            heading.set_fontfamily(FONT_FAMILY)
            heading.set_fontsize(RC_PARAMS["axes.titlesize"])
        axis.tick_params(axis="both", which="both", labelsize=RC_PARAMS["xtick.labelsize"])
        for label in list(axis.get_xticklabels()) + list(axis.get_yticklabels()):
            label.set_fontfamily(FONT_FAMILY)
        legend = axis.get_legend()
        if legend is not None:
            legend.set_in_layout(True)
            for text in legend.get_texts():
                text.set_fontfamily(FONT_FAMILY)
                text.set_fontsize(LEGEND_FONT_SIZE)
            legend.get_title().set_fontfamily(FONT_FAMILY)
            legend.get_title().set_fontsize(LEGEND_FONT_SIZE)
        for text in axis.texts:
            text.set_fontfamily(FONT_FAMILY)
            normalized = text.get_text().strip().lower().strip("()")
            if normalized in set("abcdefghijkl"):
                text.set_fontsize(max(float(text.get_fontsize()), 18.0))
        for line in axis.lines:
            line.set_linewidth(max(float(line.get_linewidth()), RC_PARAMS["lines.linewidth"] if line.get_label() != "_nolegend_" else 1.2))
            if line.get_marker() not in (None, "None", "", " "):
                line.set_markersize(max(float(line.get_markersize()), RC_PARAMS["lines.markersize"]))
    if figure_name == "pinn_assisted_classical_shooting":
        # The two stacked-bar legends share several gates.  A single legend in
        # the inter-row whitespace prevents 20 pt text from obscuring bars.
        unique: dict[str, Any] = {}
        for axis in figure.axes[1:3]:
            handles, labels = axis.get_legend_handles_labels()
            unique.update({label: handle for handle, label in zip(handles, labels)})
            legend = axis.get_legend()
            if legend is not None:
                legend.remove()
        shared = figure.legend(
            list(unique.values()), list(unique), loc="center",
            bbox_to_anchor=(0.5, 0.505), ncol=4, frameon=False,
            columnspacing=1.5, handletextpad=0.5,
        )
        shared.set_in_layout(False)
    for legend in figure.legends:
        legend.set_in_layout(True)
        for text in legend.get_texts():
            text.set_fontfamily(FONT_FAMILY)
            text.set_fontsize(LEGEND_FONT_SIZE)
        legend.get_title().set_fontfamily(FONT_FAMILY)
        legend.get_title().set_fontsize(LEGEND_FONT_SIZE)
    for text in figure.findobj(match=Text):
        text.set_fontfamily(FONT_FAMILY)
    apply_semantic_colors(figure, figure_name)
    return figure


def export_one(figure: Figure, figure_name: str, staging: Path) -> list[Path]:
    harmonize_figure(figure, figure_name)
    outputs = export_publication_figure(figure, staging / figure_name)
    plt.close(figure)
    return outputs


SUBSONIC_FIGURES = {
    "acceptance_rescoring_transitions",
    "classical_anchor_budget_ablation",
    "classical_anchor_influence",
    "classical_blumen_branch_validation",
    "classical_refinement_error_distributions",
    "classical_spectral_landscape",
    "independent_benchmark_modal_error_distributions",
    "independent_benchmark_seed_variability",
    "independent_benchmark_spectral_branches",
    "method_success_and_spectral_error",
    "modal_representation_comparison",
    "neural_atlas_coverage_and_test_errors",
    "neural_atlas_error_distributions",
    "neural_atlas_routing",
    "neural_seed_sensitivity",
    "neural_training_history",
    "representative_classical_eigenmode",
    "shooting_budget_and_seed_sensitivity",
    "three_family_eigenmode_comparison",
}

SUPERSONIC_FIGURES = {
    "accuracy_and_computational_cost",
    "additional_classical_certification",
    "classical_reference_certification",
    "complex_eigenmode_reconstruction",
    "local_spectral_branch_multiplicity",
    "pinn_assisted_classical_shooting",
    "robustness_and_local_failure_structure",
    "spectral_prediction_accuracy",
}

CROSS_FIGURES = {
    "configuration_sensitivity",
    "direct_inference_and_fixed_root_timing",
    "historical_spectral_search_timing",
    "supersonic_pipeline_timing",
}

AFFECTED = SUBSONIC_FIGURES | SUPERSONIC_FIGURES | CROSS_FIGURES


SOURCE_PATHS: dict[str, list[str]] = {
    "classical_spectral_landscape": ["subsonic/evaluation/uncertainty/jean_zay_final_run/CLASSICAL_CONTINUITY_V1/RESULTS/TEST_LOCAL_CONTINUITY_2000.csv"],
    "representative_classical_eigenmode": ["subsonic/evaluation/uncertainty/jean_zay_final_run/CLASSICAL_CONTINUITY_V1/RESULTS/TEST_LOCAL_CONTINUITY_2000.csv", "subsonic/data/classical/test/SEALED_TEST_2000"],
    "independent_benchmark_spectral_branches": ["subsonic/evaluation/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv", "subsonic/experiments/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_anchor_points.csv"],
    "neural_atlas_coverage_and_test_errors": ["subsonic/experiments/results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01/atlas/ATLAS.json", "subsonic/experiments/results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01/final_evaluation/SEALED_RESULTS.csv", "subsonic/experiments/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_2345/data/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv"],
    "three_family_eigenmode_comparison": ["subsonic/experiments/results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01/atlas/ATLAS.json", "subsonic/data/p3/sealed_test2000_v1/labels"],
    "neural_seed_sensitivity": ["subsonic/experiments/results/p1/fixed_M_alpha_snapshot/frozen_campaign/analysis/P1_FROZEN_2026-09-24_trajectory.csv", "subsonic/evaluation/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv"],
    "neural_training_history": ["subsonic/experiments/results/p1/fixed_M_alpha_snapshot/frozen_campaign/runs_20k"],
    "classical_anchor_influence": ["subsonic/experiments/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_paired_summary.csv"],
    "independent_benchmark_modal_error_distributions": ["subsonic/evaluation/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv"],
    "independent_benchmark_seed_variability": ["subsonic/evaluation/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv"],
    "neural_atlas_routing": ["subsonic/data/p3/atlas_metadata/EXPERT_SUMMARY_50.tsv"],
    "neural_atlas_error_distributions": ["subsonic/experiments/results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01/final_evaluation/SEALED_RESULTS.csv"],
    "classical_anchor_budget_ablation": ["subsonic/experiments/results/p3/c50_all17_campaigns/C50_N720_ANCHOR_BUDGET_ABLATION_V1/POSTTRAIN_AUDIT_V1_20261105/SCIENTIFIC_EVIDENCE_V1/METRIC_SUMMARIES.csv"],
    "shooting_budget_and_seed_sensitivity": ["subsonic/evaluation/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv"],
    "method_success_and_spectral_error": ["subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/PINN_DIRECT_FROZEN_BY_POINT.csv", "subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/PINN_SEEDED_SHOOTING_BY_POINT.csv", "subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/RANDOM_SEEDED_SHOOTING_BY_POINT.csv"],
    "acceptance_rescoring_transitions": ["subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/P4_PAIRED_TRANSITIONS.csv", "subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/PINN_DIRECT_FROZEN_BY_POINT.csv", "subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/PINN_SEEDED_SHOOTING_BY_POINT.csv"],
    "classical_refinement_error_distributions": ["subsonic/evaluation/uncertainty/jean_zay_final_run/CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_ALL_2012.csv"],
    "modal_representation_comparison": ["subsonic/experiments/results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01/atlas/ATLAS.json", "subsonic/experiments/results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/configs/experts"],
    "classical_blumen_branch_validation": ["subsonic/data/literature/blumen_1970/subsonic/digitized_isolines", "subsonic/experiments/results/p0/blumen_overlay_validation/subsonic_hybrid_growth_map.csv", "subsonic/experiments/results/p0/blumen_overlay_validation/subsonic_primary_25x25_sensitivity_map.csv"],
}


def _expand_sources(items: Iterable[str]) -> list[Path]:
    expanded: list[Path] = []
    for item in items:
        path = ROOT / item
        if path.is_dir():
            expanded.extend(sorted(p for p in path.rglob("*") if p.is_file()))
        elif path.is_file():
            expanded.append(path)
        else:
            raise FileNotFoundError(path)
    return expanded


def make_virtual_subsonic_root(scratch: Path) -> Path:
    virtual = scratch / "source_root"
    results = virtual / "results"
    results.mkdir(parents=True, exist_ok=True)
    for name in ("p0", "p1", "p2", "p3", "p4"):
        link = results / name
        if not link.exists():
            link.symlink_to(SUB / "experiments/results" / name, target_is_directory=True)
    for link, target in (
        (results / "uncertainty", SUB / "evaluation/uncertainty"),
        (virtual / "data", SUB / "data"),
        (virtual / "scripts", SUB / "scripts"),
    ):
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
    return virtual


def make_virtual_supersonic_root(scratch: Path) -> Path:
    """Expose the historical generator's original layout through read-only links."""
    virtual = scratch / "supersonic_source_root"
    virtual.mkdir(parents=True, exist_ok=True)
    mappings = {
        "02_PIPELINES": SUP / "scripts/pipelines",
        "03_REFERENCES": SUP / "classical/references",
        "04_RESULTS": SUP / "evaluation/results",
        "06_MANIFESTS": SUP / "provenance/manifests",
        "07_SHOOTING_BENCHMARK": SUP / "benchmarks/shooting",
        "08_RUNTIME": SUP / "experiments/runtime",
    }
    for name, target in mappings.items():
        link = virtual / name
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
    assets = virtual / "09_ARTICLE_ASSETS"
    assets.mkdir(parents=True, exist_ok=True)
    style = assets / "FIGURE_STYLE.json"
    if not style.exists():
        style.symlink_to(HIST_SUP_TREE / "historical/FIGURE_STYLE.json")
    return virtual


def configure_sub_module(module: ModuleType, scratch: Path, source_root: Path) -> None:
    module.ROOT = source_root
    for name in ("MAIN", "ARTICLE", "SUPP", "SUPPLEMENTARY", "SHOWCASE", "INTERMEDIATE", "AUDIT", "TABLE_CSV", "TABLE_TEX", "VALIDATION"):
        if hasattr(module, name):
            setattr(module, name, scratch / name.lower())
    for path in [scratch / x for x in ("main", "article", "supp", "supplementary", "showcase", "intermediate", "audit", "table_csv", "table_tex", "validation")]:
        path.mkdir(parents=True, exist_ok=True)
    for name, value in {
        "CLASSICAL": BLACK,
        "PINN": SUB_COLOR,
        "PINN_DARK": SUB_COLOR,
        "SEEDED": SUB_COLOR,
        "GREEN": SUB_COLOR,
        "RANDOM": RANDOM_COLOR,
        "BLUE": RANDOM_COLOR,
    }.items():
        if hasattr(module, name):
            setattr(module, name, value)


def regenerate_subsonic(staging: Path, scratch: Path, selected: set[str]) -> dict[str, list[str]]:
    if not selected:
        return {}
    generated: dict[str, list[str]] = {}
    core = load_module(HIST_SUB / "generate_core_assets.py", "kh_active_sub_core")
    sys.modules["generate_core_assets"] = core
    final = load_module(HIST_SUB / "generate_final_scientific_assets.py", "kh_active_sub_final")
    corrected = load_module(HIST_SUB / "generate_corrected_p0_p4_figures.py", "kh_active_sub_corrected")
    source_root = make_virtual_subsonic_root(scratch)
    for module in (core, final, corrected):
        configure_sub_module(module, scratch, source_root)
    final.P3_ANCHOR_BUDGET_SOURCE = source_root / "results/p3/c50_all17_campaigns/C50_N720_ANCHOR_BUDGET_ABLATION_V1/POSTTRAIN_AUDIT_V1_20261105/SCIENTIFIC_EVIDENCE_V1/METRIC_SUMMARIES.csv"
    corrected.P4_ROOT = source_root / "results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3"
    corrected.P4_POINTS = corrected.P4_ROOT / "P4_POINTWISE_SPECTRAL_ERROR_BOUNDS_42000.csv"
    corrected.P4_CONFIGS = corrected.P4_ROOT / "P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv"
    corrected.P0_REFINEMENT = source_root / "results/uncertainty/jean_zay_final_run/CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_ALL_2012.csv"
    corrected.P0_STATUS = corrected.P0_REFINEMENT.with_name("CLASSICAL_REFINEMENT_STATUS.json")
    corrected.COLORS = {corrected.METHODS[0]: SUB_COLOR, corrected.METHODS[1]: SUB_COLOR, corrected.METHODS[2]: RANDOM_COLOR}

    active = {"name": ""}

    def capture(figure: Figure, _stem: Path, **_: Any) -> list[Path]:
        outputs = export_one(figure, active["name"], staging)
        generated[active["name"]] = [str(p) for p in outputs]
        return outputs

    core.export_figure = capture
    final.export_figure = capture
    corrected.export = capture
    builders: dict[str, Callable[[], Any]] = {
        "classical_spectral_landscape": core.p0_spectral_landscape,
        "representative_classical_eigenmode": core.p0_classical_mode,
        "independent_benchmark_spectral_branches": core.p2_spectral_branches,
        "neural_atlas_coverage_and_test_errors": core.p3_atlas_and_errors,
        "three_family_eigenmode_comparison": core.p3_mode_comparisons,
        "neural_seed_sensitivity": final.p1_seed_sensitivity_article,
        "neural_training_history": final.p1_training_history,
        "classical_anchor_influence": final.p2_anchor_influence,
        "independent_benchmark_modal_error_distributions": final.p2_modal_error_ecdf,
        "independent_benchmark_seed_variability": final.p2_seed_bands,
        "neural_atlas_routing": final.p3_routing,
        "neural_atlas_error_distributions": final.p3_error_ecdf,
        "shooting_budget_and_seed_sensitivity": final.p4_budget_seed,
    }
    for name, builder in builders.items():
        if name not in selected:
            continue
        active["name"] = name
        builder()

    if "classical_anchor_budget_ablation" in selected:
        figure = final.build_p3_anchor_budget_ablation(with_title=False)
        generated["classical_anchor_budget_ablation"] = [
            str(path) for path in export_one(figure, "classical_anchor_budget_ablation", staging)
        ]

    if "method_success_and_spectral_error" in selected:
        generated["method_success_and_spectral_error"] = [
            str(path) for path in export_one(build_subsonic_method_figure(), "method_success_and_spectral_error", staging)
        ]
    if "acceptance_rescoring_transitions" in selected:
        generated["acceptance_rescoring_transitions"] = [
            str(path) for path in export_one(build_subsonic_transition_figure(), "acceptance_rescoring_transitions", staging)
        ]
    if "classical_refinement_error_distributions" in selected:
        _points, _configs, refinement, _audit = corrected.load_and_audit()
        active["name"] = "classical_refinement_error_distributions"
        corrected.p0_refinement(refinement, scratch / "unused", with_title=False, article=True)

    if "modal_representation_comparison" in selected:
        module = load_module(HIST_SUB / "generate_p3_modal_formulations.py", "kh_active_modal_formulations")
        module.ROOT = source_root
        module.RELEASE = source_root / "results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"
        module.ATLAS_PATH = module.RELEASE / "runs/C50_N720_SPECTRAL_MODAL_FULL_01/atlas/ATLAS.json"
        module.CONFIG_DIR = module.RELEASE / "configs/experts"
        atlas, models = module.load_and_validate()
        figure = module.build_figure(models, with_title=False)
        generated["modal_representation_comparison"] = [str(p) for p in export_one(figure, "modal_representation_comparison", staging)]

    if "classical_blumen_branch_validation" in selected:
        module = load_module(HIST_SUB / "generate_p0_blumen_overlay_validation.py", "kh_active_blumen")
        module.ROOT = source_root
        module.BLUMEN_DIR = source_root / "data/literature/blumen_1970/subsonic/digitized_isolines"
        module.HYBRID_GRID = source_root / "results/p0/blumen_overlay_validation/subsonic_hybrid_growth_map.csv"
        module.PRIMARY_GRID = source_root / "results/p0/blumen_overlay_validation/subsonic_primary_25x25_sensitivity_map.csv"
        module.configure_style = apply_publication_style
        blumen = module.load_blumen()
        _frame, machs, alphas, omega = module.load_grid(module.HYBRID_GRID, module.EXPECTED_HYBRID_HASH)
        original_savefig = Figure.savefig
        touched: set[int] = set()

        def guarded_savefig(figure: Figure, *args: Any, **kwargs: Any) -> Any:
            if id(figure) not in touched:
                harmonize_figure(figure, "classical_blumen_branch_validation")
                touched.add(id(figure))
            if args and Path(args[0]).suffix.lower() == ".png":
                kwargs["dpi"] = FIGURE_DPI
            return original_savefig(figure, *args, **kwargs)

        Figure.savefig = guarded_savefig
        try:
            module.plot_overlay(blumen, machs, alphas, omega, staging / "classical_blumen_branch_validation", False)
        finally:
            Figure.savefig = original_savefig
        generated["classical_blumen_branch_validation"] = [str((staging / "classical_blumen_branch_validation").with_suffix(f".{x}")) for x in ("pdf", "png", "svg")]
    return generated


def regenerate_supersonic(staging: Path, scratch: Path, selected: set[str], source_records: dict[str, list[Path]]) -> dict[str, list[str]]:
    if not selected:
        return {}
    generated: dict[str, list[str]] = {}
    source_root = make_virtual_supersonic_root(scratch)
    section = load_module(
        HIST_SUP / "generate_section3_assets.py",
        "kh_active_sup_section3",
        {"ROOT = SCRIPT.parents[2]": f"ROOT = Path({str(source_root)!r})"},
    )
    section.DIRECT = SUP_COLOR
    section.PINN_SHOOT = SUP_COLOR
    section.RANDOM = RANDOM_COLOR
    section.BLACK = BLACK
    section.PNG_DPI = FIGURE_DPI
    active = {"name": ""}

    def produce(_asset_id: str, _title: str, _caption: str, _limits: list[str], sources: list[Path], _data_rows: list[dict[str, Any]], draw: Callable[[bool], Figure], **_: Any) -> None:
        figure = draw(False)
        outputs = export_one(figure, active["name"], staging)
        generated[active["name"]] = [str(p) for p in outputs]
        source_records[active["name"]] = list(sources)

    section.produce_figure = produce
    section.generate_s01_tables = lambda _rows: None

    atlas_paths = {
        "REFERENCE": SUP_NEAREST / "POINTWISE_REFERENCE_2000.csv",
        "SEED_2345": SUP_NEAREST / "POINTWISE_SEED_2345_2000.csv",
        "SEED_3456": SUP_NEAREST / "POINTWISE_SEED_3456_2000.csv",
    }
    canonical_atlas = {name: read_csv_rows(path) for name, path in atlas_paths.items()}

    if "spectral_prediction_accuracy" in selected:
        reference = canonical_atlas["REFERENCE"]
        categories: Counter[str] = Counter()
        for row in reference:
            flags = section.s5_flags(row)
            failed = [key for key, passed in flags.items() if not passed]
            cr = any(key.startswith("cr") for key in failed)
            ci = any(key.startswith("ci") for key in failed)
            growth = "growth" in failed
            category = "PASS" if not failed else "CR_ONLY" if cr and not ci and not growth else "CI_ONLY" if ci and not cr and not growth else "GROWTH_ONLY" if growth and not cr and not ci else "COMBINED"
            categories[category] += 1
        if categories["PASS"] != 1880:
            raise RuntimeError(f"Nearest-anchor spectral count drift: {categories}")
        generated["spectral_prediction_accuracy"] = [
            str(path) for path in export_one(section.draw_f03(False, reference, categories), "spectral_prediction_accuracy", staging)
        ]
        source_records["spectral_prediction_accuracy"] = [atlas_paths["REFERENCE"], SUP_NEAREST / "ROUTING_2000.csv"]

    if "robustness_and_local_failure_structure" in selected:
        grouped: list[dict[str, Any]] = []
        for atlas_name, rows in canonical_atlas.items():
            for parent in sorted({row["parent"] for row in rows}):
                local = [row for row in rows if row["parent"] == parent]
                grouped.append({
                    "atlas": atlas_name,
                    "parent": parent,
                    "n": len(local),
                    "s5_pass": sum(int(row["s5_pass"]) for row in local),
                    "s8_pass": sum(int(row["modal_pass"]) for row in local),
                    "joint_pass": sum(int(row["joint_pass"]) for row in local),
                    "joint_pct": 100 * sum(int(row["joint_pass"]) for row in local) / len(local),
                })
        indexed = {name: {row["target_id"]: row for row in rows} for name, rows in canonical_atlas.items()}
        comparison: list[dict[str, str]] = []
        for target_id in sorted(indexed["REFERENCE"], key=int):
            ref = indexed["REFERENCE"][target_id]
            seed_a = indexed["SEED_2345"][target_id]
            seed_b = indexed["SEED_3456"][target_id]
            comparison.append({
                "target_id": target_id,
                "Mach": ref["Mach"],
                "alpha": ref["alpha"],
                "parent": ref["parent"],
                "reference_joint": ref["joint_pass"],
                "seed2345_joint": seed_a["joint_pass"],
                "seed3456_joint": seed_b["joint_pass"],
                "abs_delta_cr_between_seeds": str(abs(float(seed_a["cr_pred"]) - float(seed_b["cr_pred"]))),
                "abs_delta_ci_between_seeds": str(abs(float(seed_a["ci_pred"]) - float(seed_b["ci_pred"]))),
            })
        common_failures = sum(row["reference_joint"] == row["seed2345_joint"] == row["seed3456_joint"] == "0" for row in comparison)
        common_successes = sum(row["reference_joint"] == row["seed2345_joint"] == row["seed3456_joint"] == "1" for row in comparison)
        if (common_successes, common_failures) != (1765, 69):
            raise RuntimeError(f"Nearest-anchor robustness drift: {(common_successes, common_failures)}")
        generated["robustness_and_local_failure_structure"] = [
            str(path) for path in export_one(section.draw_f05(False, canonical_atlas, grouped, comparison), "robustness_and_local_failure_structure", staging)
        ]
        source_records["robustness_and_local_failure_structure"] = list(atlas_paths.values()) + [SUP_NEAREST / "ROUTING_2000.csv"]

    calls = {
        "pinn_assisted_classical_shooting": section.generate_f06,
        "accuracy_and_computational_cost": section.generate_f07,
        "classical_reference_certification": section.generate_s01,
        "local_spectral_branch_multiplicity": section.generate_s01b,
        "additional_classical_certification": section.generate_s01c,
    }
    for name, call in calls.items():
        if name in selected:
            active["name"] = name
            call()

    if "complex_eigenmode_reconstruction" in selected:
        f04 = load_module(
            HIST_SUP / "generate_f04_complex_eigenmodes.py",
            "kh_active_sup_f04",
            {"ROOT = SCRIPT.parents[2]": f"ROOT = Path({str(source_root)!r})"},
        )
        f04.DATA = HIST_SUP_TREE / "historical/FIGURES/F04/data"
        f04.REPRO_PATH = f04.DATA / "F04_REPRODUCTION_CHECKS.json"
        fields, metadata, _reproduction = f04.load_fields()
        figure = f04.draw_figure(False, fields, metadata)
        outputs = export_one(figure, "complex_eigenmode_reconstruction", staging)
        generated["complex_eigenmode_reconstruction"] = [str(p) for p in outputs]
        source_records["complex_eigenmode_reconstruction"] = [f04.REPRO_PATH] + sorted(f04.DATA.glob("F04_TARGET_*_FIELDS.npz")) + sorted(f04.DATA.glob("F04_TARGET_*_METADATA.json"))
    return generated


def regenerate_cross_regime(staging: Path, scratch: Path, selected: set[str], source_records: dict[str, list[Path]]) -> dict[str, list[str]]:
    if not selected:
        return {}
    generated: dict[str, list[str]] = {}
    if "configuration_sensitivity" in selected:
        source = HIST_RELEASES / "KH_CROSS_REGIME_ARTICLE_V2_1/FIGURE_SOURCES/scripts/build_kh_v21.py"
        module = load_module(source, "kh_active_cross_v21")
        module.OUT = scratch / "cross_v21"

        def save(figure: Figure, _name: str) -> None:
            outputs = export_one(figure, "configuration_sensitivity", staging)
            generated["configuration_sensitivity"] = [str(p) for p in outputs]

        module.save = save
        module.make_cf05a()
        source_records["configuration_sensitivity"] = sorted(module.DATA.glob("*.csv"))

    timing_selected = selected & {"direct_inference_and_fixed_root_timing", "historical_spectral_search_timing", "supersonic_pipeline_timing"}
    if timing_selected:
        timing_root = HIST_RELEASES / "KH_COMPUTATIONAL_TIMING_V1"
        source = timing_root / "generate.py"
        timing_out = scratch / "timing"
        timing_tables = scratch / "timing_tables"
        timing_out.mkdir(parents=True, exist_ok=True)
        timing_tables.mkdir(parents=True, exist_ok=True)
        code = source.read_text(encoding="utf-8")
        code = code.replace("ROOT=Path(__file__).resolve().parent", f"ROOT=Path({str(timing_root)!r})")
        code = code.replace("I=ROOT/'inputs'; T=ROOT/'tables'; F=ROOT/'figures'", f"I=ROOT/'inputs'; T=Path({str(timing_tables)!r}); F=Path({str(timing_out)!r})")
        code = code.replace("def save(fig,name):\n    for ext in ['pdf','svg','png']:fig.savefig(F/f'{name}.{ext}',dpi=300)", "def save(fig,name):\n    harmonize_figure(fig, TIMING_NAME_MAP[name])\n    for ext in ['pdf','svg','png']: fig.savefig(F/f'{name}.{ext}', dpi=360 if ext == 'png' else None, bbox_inches='tight', facecolor='white')\n    plt.close(fig)")
        code = code.replace("(ROOT/'VALIDATION.json').write_text", f"Path({str(scratch / 'timing_validation.json')!r}).write_text")
        namespace: dict[str, Any] = {
            "__file__": str(source),
            "__name__": "kh_active_timing",
            "harmonize_figure": harmonize_figure,
            "TIMING_NAME_MAP": {
                "CT01_DIRECT_AND_FIXED_ROOT": "direct_inference_and_fixed_root_timing",
                "CT02_HISTORICAL_SPECTRAL_SEARCH": "historical_spectral_search_timing",
                "CT03_SUPERSONIC_PIPELINE": "supersonic_pipeline_timing",
            },
        }
        exec(compile(code, str(source), "exec"), namespace)
        for stem, name in namespace["TIMING_NAME_MAP"].items():
            if name not in timing_selected:
                continue
            outputs = []
            for extension in ("pdf", "png", "svg"):
                old = timing_out / f"{stem}.{extension}"
                new = staging / f"{name}.{extension}"
                shutil.copy2(old, new)
                outputs.append(str(new))
            generated[name] = outputs
            source_records[name] = sorted((timing_root / "inputs").glob("*"))
    return generated


def registered_affected() -> tuple[list[dict[str, str]], set[str]]:
    rows = list(csv.DictReader(REGISTRY.open(newline="", encoding="utf-8")))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    failures = {item["path"] for item in audit["legend_20pt"]["failures"]}
    affected = {row["figure_name"] for row in rows if row["output_path"] in failures}
    if affected != AFFECTED:
        raise RuntimeError(f"Affected-set drift: registry={sorted(affected)} expected={sorted(AFFECTED)}")
    return rows, affected


def png_metadata(path: Path) -> dict[str, Any]:
    with Image.open(path) as image:
        return {"width_px": image.width, "height_px": image.height, "dpi": list(image.info.get("dpi", (None, None)))}


def source_hash_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records = []
    for path in sorted(set(p.resolve() for p in paths)):
        records.append({"path": path.relative_to(ROOT.resolve()).as_posix(), "sha256": sha256(path), "size_bytes": path.stat().st_size})
    return records


def synchronize_and_update_registry(rows: list[dict[str, str]], staging: Path, generated_names: set[str], sources: dict[str, list[Path]]) -> dict[str, Any]:
    fields = list(rows[0])
    for field in ("canonical_output_path", "source_data_sha256", "style_version", "export_dimensions", "manuscript_classification", "manuscript_section"):
        if field not in fields:
            fields.append(field)
    destinations: dict[str, list[Path]] = defaultdict(list)
    for row in rows:
        if row["figure_name"] in generated_names:
            destinations[row["figure_name"]].append(ROOT / row["output_path"])
    manifest: dict[str, Any] = {
        "status": "PASS",
        "style_version": "kh_publication_style_v2_legend20_2026-12-17",
        "scientific_computation_performed": False,
        "figures": {},
    }
    for name in sorted(generated_names):
        source_records = source_hash_records(sources.get(name, _expand_sources(SOURCE_PATHS[name])))
        canonical_candidates = [path for path in destinations[name] if "assets_article" not in path.parts and path.parent.name != "article"]
        if not canonical_candidates:
            canonical_candidates = [path for path in destinations[name] if "assets_article" not in path.parts]
        canonical_by_format = {extension: sorted(path for path in canonical_candidates if path.suffix == f".{extension}")[0] for extension in ("pdf", "png", "svg")}
        for extension, canonical in canonical_by_format.items():
            source_output = staging / f"{name}.{extension}"
            canonical.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_output, canonical)
            for destination in destinations[name]:
                if destination.suffix == f".{extension}":
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.resolve() != canonical.resolve():
                        shutil.copy2(canonical, destination)
        for row in rows:
            if row["figure_name"] != name:
                continue
            output = ROOT / row["output_path"]
            canonical = canonical_by_format[row["output_format"]]
            row["output_sha256"] = sha256(output)
            row["source_data_paths"] = ";".join(record["path"] for record in source_records)
            row["source_data_sha256"] = ";".join(f"{record['path']}={record['sha256']}" for record in source_records)
            row["generation_script"] = "scripts/figure_generation/regenerate_affected_figures.py"
            row["style_configuration"] = "scripts/figure_generation/kh_publication_style.py"
            row["style_version"] = manifest["style_version"]
            row["regeneration_status"] = "genuinely_regenerated_from_frozen_validated_sources"
            row["publication_title_status"] = "verified_no_general_title"
            row["materialization_method"] = "byte_identical_copy_from_authoritative_regenerated_output"
            row["canonical_output_path"] = canonical.relative_to(ROOT).as_posix()
            if row["output_format"] == "png":
                dimensions = png_metadata(output)
                row["export_dimensions"] = f"{dimensions['width_px']}x{dimensions['height_px']}px@{dimensions['dpi'][0]:.3f}dpi"
            else:
                row["export_dimensions"] = "vector; bounding box verified by graphics audit"
        output_records = {}
        for extension, canonical in canonical_by_format.items():
            output_records[extension] = {
                "canonical_path": canonical.relative_to(ROOT).as_posix(),
                "sha256": sha256(canonical),
                "destinations": sorted(path.relative_to(ROOT).as_posix() for path in destinations[name] if path.suffix == f".{extension}"),
            }
            if not all(sha256(ROOT / destination) == output_records[extension]["sha256"] for destination in output_records[extension]["destinations"]):
                raise RuntimeError(f"Synchronization failure for {name}.{extension}")
        manifest["figures"][name] = {"sources": source_records, "outputs": output_records, "visual_review": "PENDING"}
    temporary = REGISTRY.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, REGISTRY)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=sorted(AFFECTED), help="Regenerate one affected figure")
    parser.add_argument("--verify-only", action="store_true", help="Verify regenerated outputs and registry hashes without drawing")
    parser.add_argument("--stage-only", action="store_true", help="Draw canonical outputs without modifying active collections or the registry")
    parser.add_argument("--staging-directory", type=Path, help="Persistent output directory used with --stage-only")
    args = parser.parse_args()
    rows, affected = registered_affected()
    selected = {args.figure} if args.figure else affected
    if args.verify_only:
        for row in rows:
            if row["figure_name"] in selected and sha256(ROOT / row["output_path"]) != row["output_sha256"]:
                raise RuntimeError(f"Output hash mismatch: {row['output_path']}")
        print(f"verified_figures={len(selected)}")
        return
    if args.stage_only and args.staging_directory is None:
        raise SystemExit("--stage-only requires --staging-directory")
    temporary_context = tempfile.TemporaryDirectory(prefix="article_kh_graphical_regeneration_") if not args.stage_only else None
    try:
        temp = args.staging_directory.resolve() if args.stage_only else Path(temporary_context.name)
        staging = temp / "canonical"
        scratch = temp / "scratch"
        staging.mkdir(parents=True, exist_ok=True)
        scratch.mkdir(parents=True, exist_ok=True)
        source_records: dict[str, list[Path]] = {}
        generated: dict[str, list[str]] = {}
        generated.update(regenerate_subsonic(staging, scratch / "subsonic", selected & SUBSONIC_FIGURES))
        generated.update(regenerate_supersonic(staging, scratch, selected & SUPERSONIC_FIGURES, source_records))
        generated.update(regenerate_cross_regime(staging, scratch / "cross", selected & CROSS_FIGURES, source_records))
        missing = selected - set(generated)
        if missing:
            raise RuntimeError(f"Figures not regenerated: {sorted(missing)}")
        if args.stage_only:
            payload = {
                "status": "STAGED_NOT_SYNCHRONIZED",
                "scientific_computation_performed": False,
                "figures": sorted(generated),
                "outputs": generated,
            }
            (temp / "STAGING_MANIFEST.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        else:
            synchronize_and_update_registry(rows, staging, set(generated), source_records)
    finally:
        if temporary_context is not None:
            temporary_context.cleanup()
    print(f"regenerated_unique_figures={len(generated)}")
    print(f"synchronized_registered_outputs={sum(1 for row in rows if row['figure_name'] in generated)}")


if __name__ == "__main__":
    main()
