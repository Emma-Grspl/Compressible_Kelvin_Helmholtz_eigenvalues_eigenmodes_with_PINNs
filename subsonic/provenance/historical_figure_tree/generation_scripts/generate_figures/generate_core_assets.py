#!/usr/bin/env python3
"""Generate source-backed core figures for the KH subsonic article.

No solver, training loop, or full evaluation campaign is run.  Every numeric
panel consumes frozen CSV/JSON/NPZ results already present in the repository;
the P3 mode comparison performs three read-only checkpoint inferences through
the same portable runtime validated in ``validation/local_inference_20261122``.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import binned_statistic_2d


ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "figures/main"
SUPP = ROOT / "figures/supplementary"
SHOWCASE = ROOT / "assets/showcase/summary_diagrams"
INTERMEDIATE = ROOT / "assets/full/intermediate_plot_data"
AUDIT = ROOT / "assets/full/audit_exports"
TABLE_CSV = ROOT / "tables/csv"
TABLE_TEX = ROOT / "tables/latex"

CLASSICAL = "#111111"
PINN = "#D45A9E"
PINN_DARK = "#9E3D78"
RANDOM = "#0072B2"
SEEDED = "#009E73"
BLUE = RANDOM
ORANGE = "#E69F00"
GREEN = SEEDED
VERMILLION = "#D55E00"
PURPLE = PINN
SKY = "#56B4E9"
YELLOW = "#F0E442"
GRAY = "#5F6368"
LIGHT = "#F3F5F7"


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11.5,
        "axes.titlesize": 14, "axes.labelsize": 12.5,
        "legend.fontsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#D9DDE2", "grid.linewidth": 0.45,
        "grid.alpha": 0.7, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.bbox": "tight", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def ensure_dirs() -> None:
    for directory in (MAIN, SUPP, SHOWCASE, INTERMEDIATE, AUDIT, TABLE_CSV, TABLE_TEX):
        directory.mkdir(parents=True, exist_ok=True)


def export_figure(fig: plt.Figure, stem: Path, *, pdf: bool = True, dpi: int = 320) -> list[Path]:
    outputs: list[Path] = []
    if pdf:
        fig.savefig(stem.with_suffix(".pdf"))
        outputs.append(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    outputs.append(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=dpi)
    outputs.append(stem.with_suffix(".png"))
    plt.close(fig)
    return outputs


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.08, 1.015, label, transform=ax.transAxes, weight="bold", fontsize=14, va="bottom")


def add_box(ax: plt.Axes, xy: tuple[float, float], width: float, height: float, text: str,
            color: str, *, fontsize: float = 11.0, edge: str | None = None) -> None:
    patch = FancyBboxPatch(
        xy, width, height, boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=color, edgecolor=edge or color, linewidth=1.0,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center",
            fontsize=fontsize, color="white" if color not in {LIGHT, YELLOW} else "#202124")


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = GRAY) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
                                 color=color, linewidth=1.1))


def training_schematics() -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(20.0, 7.0))
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax = axes[0]
    panel_label(ax, "a")
    ax.set_title("P1: fixed-point physics-only PINN", loc="left", weight="bold")
    add_box(ax, (0.04, .77), .28, .12, "$M=0.5$\n$\\alpha=0.5$, $\\xi$", CLASSICAL)
    add_box(ax, (.40, .77), .27, .12, "Riccati PINN\ntwo modal experts", PINN)
    add_box(ax, (.74, .77), .22, .12, "$c_i$\n$\\gamma=\\kappa+iq$", PINN_DARK)
    arrow(ax, (.32, .83), (.40, .83)); arrow(ax, (.67, .83), (.74, .83))
    add_box(ax, (.06, .45), .25, .13, "Interior and boundary\ncollocation", "#777777")
    add_box(ax, (.40, .43), .27, .17, "ODE residuals\nBC and center\nRiccati constraints", PINN)
    arrow(ax, (.31, .515), (.40, .515)); arrow(ax, (.54, .43), (.54, .33))
    add_box(ax, (.35, .17), .38, .15, "$\\mathcal{L}_{physics}$\nno $c_i$ target", GRAY)
    arrow(ax, (.35, .245), (.24, .69)); arrow(ax, (.73, .245), (.80, .69))
    ax.text(.5, .05, "5 seeds · one selected checkpoint per seed", ha="center", color=GRAY, fontsize=11)

    ax = axes[1]
    panel_label(ax, "b")
    ax.set_title("P2: fixed-$M$ physics-only and hybrid branches", loc="left", weight="bold")
    add_box(ax, (.03, .78), .25, .12, "$M=0.5$\n$\\alpha\\in[0.1,0.8]$", CLASSICAL)
    add_box(ax, (.37, .78), .27, .12, "Riccati PINN\nexperts $\\alpha\\leq0.4$ / $>0.4$", PINN, fontsize=10.3)
    add_box(ax, (.73, .78), .23, .12, "$c_i(\\alpha)$\n$\\gamma(\\xi,\\alpha)$", PINN_DARK)
    arrow(ax, (.28, .84), (.37, .84)); arrow(ax, (.64, .84), (.73, .84))
    add_box(ax, (.05, .48), .27, .14, "Physics residuals\nBC and constraints", PINN)
    add_box(ax, (.68, .47), .28, .16, "4 classical anchors\n$\\alpha=$ 0.1, 0.287,\n0.52, 0.8", CLASSICAL, fontsize=10.2)
    add_box(ax, (.35, .24), .30, .15, "$\\mathcal{L}_{physics}$\n+ hybrid supervision", GRAY)
    arrow(ax, (.32, .55), (.42, .39)); arrow(ax, (.68, .55), (.58, .39))
    arrow(ax, (.50, .24), (.50, .70));
    ax.text(.5, .10, "physics-only: supervision weight = 0\nhybrid: supervised $c_i$ and $\\gamma$ · 5 seeds", ha="center", color=GRAY, fontsize=11)

    ax = axes[2]
    panel_label(ax, "c")
    ax.set_title("P3: C50/N720 atlas with 50 experts", loc="left", weight="bold")
    add_box(ax, (.02, .80), .24, .12, "Sealed TRAIN\n720 modes", CLASSICAL)
    add_box(ax, (.37, .80), .25, .12, "Assignment to\noverlapping charts", PINN_DARK)
    add_box(ax, (.73, .80), .24, .12, "50 experts\n3 modal families", PINN)
    arrow(ax, (.26, .86), (.37, .86)); arrow(ax, (.62, .86), (.73, .86))
    add_box(ax, (.08, .54), .22, .13, "PRIMARY\nfield + modal", PINN)
    add_box(ax, (.39, .54), .22, .13, "PREFIT\n$c_i$ on anchors", PINN_DARK)
    add_box(ax, (.70, .54), .22, .13, "JOINT\nfield + $c_i$", GRAY)
    arrow(ax, (.30, .605), (.39, .605)); arrow(ax, (.61, .605), (.70, .605))
    add_box(ax, (.17, .27), .28, .13, "ATLAS.json\ndeterministic routing", PINN_DARK)
    add_box(ax, (.58, .27), .28, .13, "Sealed TEST 2000\nnever used for training", CLASSICAL)
    arrow(ax, (.81, .54), (.45, .40)); arrow(ax, (.45, .335), (.58, .335))
    ax.text(.5, .11, "$\\alpha=\\eta\\sqrt{1-M^2}$ · joint/model_state.pt checkpoints\n"
                         "final evaluation: spectral and modal criteria", ha="center", color=GRAY, fontsize=11)
    fig.suptitle("PINN training and evaluation protocols for P1, P2, and P3", fontsize=16, weight="bold", y=1.01)
    fig.tight_layout(w_pad=2.2)
    return export_figure(fig, MAIN / "training_schematics_p1_p2_p3")


def classical_test_table() -> pd.DataFrame:
    # Classical NPZ files deliberately contain physical fields only. Their
    # portable identifiers and coordinates live in this frozen P0 export.
    source = ROOT / (
        "results/uncertainty/jean_zay_final_run/CLASSICAL_CONTINUITY_V1/"
        "RESULTS/TEST_LOCAL_CONTINUITY_2000.csv"
    )
    frame = pd.read_csv(source).rename(columns={"point_id": "test_id"})
    frame = frame[["test_id", "Mach", "eta", "alpha", "ci"]].copy()
    frame["omega_i"] = frame["alpha"] * frame["ci"]
    return frame


def p0_spectral_landscape() -> list[Path]:
    data = classical_test_table()
    data.to_csv(INTERMEDIATE / "p0_classical_test2000_spectral_values.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), constrained_layout=True)
    sc = axes[0].scatter(data.Mach, data.alpha, c=data.ci, s=12, cmap="viridis", linewidths=0)
    axes[0].set(xlabel="Mach $M$", ylabel="Wavenumber $\\alpha$", title="Phase-velocity growth $c_i$")
    fig.colorbar(sc, ax=axes[0], label="$c_i$")
    sc = axes[1].scatter(data.Mach, data.alpha, c=data.omega_i, s=12, cmap="magma", linewidths=0)
    axes[1].set(xlabel="Mach $M$", ylabel="Wavenumber $\\alpha$", title="Temporal growth $\\omega_i=\\alpha c_i$")
    fig.colorbar(sc, ax=axes[1], label="$\\omega_i$")
    m = np.linspace(0, .99, 400)
    neutral = np.sqrt(1 - m * m)
    for ax in axes:
        ax.plot(m, neutral, color="white", lw=2.5, alpha=.9)
        ax.plot(m, neutral, color="#202124", lw=1.1, ls="--", label="$\\alpha^2+M^2=1$")
        ax.legend(loc="upper right")
    panel_label(axes[0], "a"); panel_label(axes[1], "b")
    fig.suptitle("P0 classical spectral values on the sealed TEST set (2,000 points)", fontsize=16, weight="bold")
    return export_figure(fig, MAIN / "p0_classical_spectral_landscape")


def get_classical_npz(test_id: str) -> Path:
    matches = list((ROOT / "data/classical/test/SEALED_TEST_2000").glob(f"*_{test_id}.npz"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one classical NPZ for {test_id}, found {matches}")
    return matches[0]


def p0_classical_mode() -> list[Path]:
    path = get_classical_npz("T2000_0000")
    with np.load(path, allow_pickle=False) as z:
        y = z["y"]; fields = {key: z[key] for key in ("p", "rho", "u", "v")}
    metadata = classical_test_table().set_index("test_id").loc["T2000_0000"]
    mach, alpha, ci = (float(metadata[key]) for key in ("Mach", "alpha", "ci"))
    mask = np.abs(y) <= 12
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharex=True, constrained_layout=True)
    labels = {"p": "$\\hat p$", "rho": "$\\hat\\rho$", "u": "$\\hat u$", "v": "$\\hat v$"}
    for label, ax, (name, values) in zip("abcd", axes.flat, fields.items()):
        ax.plot(y[mask], values.real[mask], color=CLASSICAL, lw=1.8, label="Real")
        ax.plot(y[mask], values.imag[mask], color="#777777", lw=1.7, ls="--", label="Imaginary")
        ax.axhline(0, color="#B0B5BA", lw=.6)
        ax.set_ylabel(labels[name]); ax.set_title(labels[name]); panel_label(ax, label)
    axes[1, 0].set_xlabel("$y$"); axes[1, 1].set_xlabel("$y$")
    axes[0, 0].legend(loc="best")
    fig.suptitle(f"P0 classical eigenmode T2000_0000 ($M={mach:.3f}$, $\\alpha={alpha:.3f}$, $c_i={ci:.5f}$)", fontsize=16, weight="bold")
    return export_figure(fig, MAIN / "p0_classical_mode_T2000_0000")


def p0_refinement_maps() -> list[Path]:
    source = ROOT / "results/uncertainty/jean_zay_final_run/CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_ALL_2012.csv"
    data = pd.read_csv(source)
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.7), constrained_layout=True)
    columns = ["err_ci_reference_est", "err_p_reference_est", "err_v_reference_est"]
    titles = ["Spectral reference $c_i$", "Pressure mode", "Transverse velocity"]
    for label, ax, column, title in zip("abc", axes, columns, titles):
        values = np.maximum(data[column].to_numpy(float), np.finfo(float).tiny)
        sc = ax.scatter(data.Mach, data.eta, c=values, s=10, cmap="viridis", norm=LogNorm(), linewidths=0)
        ax.set(xlabel="Mach $M$", ylabel="$\\eta$", title=title)
        fig.colorbar(sc, ax=ax, label=column)
        panel_label(ax, label)
    fig.suptitle("P0 empirical R0/R1/R2 refinement estimates (2,012 references)", fontsize=16, weight="bold")
    return export_figure(fig, SUPP / "p0_refinement_error_maps")


def p12_best() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv")


def p2_spectral_branches() -> list[Path]:
    data = p12_best().query("project == 'P2'").copy()
    anchors = pd.read_csv(ROOT / "results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_anchor_points.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.4), sharey=True)
    variants = [("physics_only", "Physics-only", PINN), ("hybrid", "Hybrid", PINN_DARK)]
    for label, ax, (variant, title, color) in zip("ab", axes, variants):
        subset = data[data.variant == variant]
        ref = subset.groupby("alpha", as_index=False).ci_ref.first().sort_values("alpha")
        ax.plot(ref.alpha, ref.ci_ref, color="#202124", lw=2.2, label="Classical reference", zorder=5)
        for seed, group in subset.groupby("seed"):
            group = group.sort_values("alpha")
            ax.plot(group.alpha, group.ci_pred, color=color, lw=1.5, alpha=.45 + .10 * (int(seed) % 3),
                    ls=["-", "--", "-.", ":", (0, (5, 1))][list(sorted(subset.seed.unique())).index(seed)], label=f"seed {seed}")
        points = anchors[anchors.variant == variant]
        ax.scatter(points.alpha, points.ci_ref, marker="D", s=45, facecolor="white", edgecolor=CLASSICAL,
                   linewidth=1.1, label="4 classical anchors", zorder=6)
        ax.set(xlabel="$\\alpha$", title=title); panel_label(ax, label)
    axes[0].set_ylabel("$c_i$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        ncol=7,
        frameon=True,
    )
    fig.subplots_adjust(left=0.065, right=0.985, top=0.84, bottom=0.19, wspace=0.10)
    fig.suptitle(
        "P2 spectral branches from selected checkpoints (5 seeds)",
        fontsize=16,
        weight="bold",
        y=0.965,
    )
    return export_figure(fig, MAIN / "p2_best_spectral_branches", dpi=360)


def p2_error_heatmaps() -> list[Path]:
    data = p12_best().query("project == 'P2'").copy()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), constrained_layout=True)
    specs = [
        ("physics_only", "ci_abs_error", "Physics-only: $|\\Delta c_i|$"),
        ("hybrid", "ci_abs_error", "Hybrid: $|\\Delta c_i|$"),
        ("physics_only", "p_rel_l2_complex_optimal_gauge", "Physics-only: $e_p$"),
        ("hybrid", "p_rel_l2_complex_optimal_gauge", "Hybrid: $e_p$"),
    ]
    for label, ax, (variant, metric, title) in zip("abcd", axes.flat, specs):
        pivot = data[data.variant == variant].pivot(index="seed", columns="alpha", values=metric).sort_index()
        image = ax.imshow(np.maximum(pivot.values, np.finfo(float).tiny), aspect="auto", cmap="magma", norm=LogNorm())
        ax.set_yticks(range(len(pivot.index)), [str(x) for x in pivot.index])
        ax.set_xticks(range(len(pivot.columns)), [f"{x:.2f}" for x in pivot.columns], rotation=45, ha="right")
        ax.set(xlabel="$\\alpha$", ylabel="Seed", title=title)
        metric_label = "$|\\Delta c_i|$" if metric == "ci_abs_error" else "Pressure relative $L^2$ error"
        fig.colorbar(image, ax=ax, fraction=.048, pad=.02, label=metric_label)
        panel_label(ax, label)
    fig.suptitle("P2 independent spectral and modal error maps", fontsize=16, weight="bold")
    return export_figure(fig, SUPP / "p2_best_error_heatmaps")


def p3_release_paths() -> tuple[Path, Path, Path]:
    release = ROOT / "results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"
    run = release / "runs/C50_N720_SPECTRAL_MODAL_FULL_01"
    return release, run / "atlas/ATLAS.json", run / "final_evaluation/SEALED_RESULTS.csv"


def p3_atlas_and_errors() -> list[Path]:
    release, atlas_path, results_path = p3_release_paths()
    atlas = json.loads(atlas_path.read_text())
    results = pd.read_csv(results_path)
    coordinate_path = ROOT / "results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_2345/data/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv"
    coordinates = pd.read_csv(coordinate_path)
    expected = json.loads((release / "configs/global/training.json").read_text())["coordinate_sha256"]
    if hashlib.sha256(coordinate_path.read_bytes()).hexdigest() != expected:
        raise RuntimeError("P3 anchor coordinate hash differs from frozen training.json")

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2), constrained_layout=True)
    ax = axes[0]
    family_colors = {"pQscaled": SKY, "pq_etaaware": ORANGE, "pq_legacy": GREEN}
    for entry in atlas["models"]:
        rect = Rectangle((entry["mach_min"], entry["eta_min"]),
                         entry["mach_max"] - entry["mach_min"], entry["eta_max"] - entry["eta_min"],
                         facecolor=family_colors[entry["family"]], edgecolor=family_colors[entry["family"]],
                         alpha=.10, linewidth=.8)
        ax.add_patch(rect)
    ax.scatter(coordinates.Mach, coordinates.eta, s=5, color="#202124", alpha=.45, label="720 TRAIN anchors")
    for family, color in family_colors.items():
        ax.scatter([], [], marker="s", s=35, color=color, alpha=.5, label=family)
    ax.set(xlabel="Mach $M$", ylabel="$\\eta$", title="50 charts and 720 anchors")
    ax.set_xlim(.0, 1.0); ax.set_ylim(0, 1.0); ax.legend(loc="lower right")
    panel_label(ax, "a")

    # Fixed bins, no interpolation: empty bins remain blank.
    bins = (20, 20)
    for label, ax, metric, title in [
        ("b", axes[1], "ci_abs_err", "Median $|\\Delta c_i|$ per bin"),
        ("c", axes[2], "p_rel", "Median modal error $e_p$ per bin"),
    ]:
        stat, xedge, yedge, _ = binned_statistic_2d(results.Mach, results.eta, results[metric],
                                                    statistic="median", bins=bins, range=[[0, 1], [0, 1]])
        masked = np.ma.masked_invalid(stat.T)
        positive = results.loc[results[metric] > 0, metric]
        mesh = ax.pcolormesh(xedge, yedge, masked, cmap="magma",
                             norm=LogNorm(vmin=positive.quantile(.01), vmax=positive.quantile(.99)), shading="auto")
        failed = ~results.historical_six_threshold_pass.astype(bool)
        ax.scatter(results.loc[failed, "Mach"], results.loc[failed, "eta"], marker="x", color=SKY,
                   s=28, linewidth=1.0, label="16 joint failures")
        ax.set(xlabel="Mach $M$", ylabel="$\\eta$", title=title)
        ax.legend(loc="upper left")
        metric_label = "$|\\Delta c_i|$" if metric == "ci_abs_err" else "Pressure relative error $e_p$"
        fig.colorbar(mesh, ax=ax, fraction=.048, pad=.02, label=metric_label)
        panel_label(ax, label)
        pd.DataFrame({
            "mach_bin_left": np.repeat(xedge[:-1], len(yedge)-1),
            "mach_bin_right": np.repeat(xedge[1:], len(yedge)-1),
            "eta_bin_left": np.tile(yedge[:-1], len(xedge)-1),
            "eta_bin_right": np.tile(yedge[1:], len(xedge)-1),
            f"median_{metric}": stat.reshape(-1),
        }).to_csv(INTERMEDIATE / f"p3_{metric}_20x20_median_bins.csv", index=False)
    fig.suptitle("P3 C50/N720 atlas and sealed TEST errors (1,984/2,000 joint successes)", fontsize=16, weight="bold")
    return export_figure(fig, MAIN / "p3_atlas_coverage_and_test_errors")


def load_portable_validator():
    path = ROOT / "scripts/verify/validate_local_inference.py"
    spec = importlib.util.spec_from_file_location("kh_portable_validation", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def p3_mode_comparisons() -> list[Path]:
    validator = load_portable_validator()
    release, atlas_path, _ = p3_release_paths()
    atlas = json.loads(atlas_path.read_text())
    if str(release) not in sys.path:
        sys.path.insert(0, str(release))
    from source.runtime.metrics import fields_from_pq, phase_alignment

    test_ids = ("T2000_0000", "T2000_0001", "T2000_0002")
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 11.5), sharex=True, constrained_layout=True)
    for row, test_id in enumerate(test_ids):
        label = json.loads((ROOT / f"data/p3/sealed_test2000_v1/labels/{test_id}.json").read_text())
        with np.load(ROOT / f"data/p3/sealed_test2000_v1/labels/{test_id}.npz", allow_pickle=False) as z:
            y, p_ref, q_ref = z["y"], z["p"], z["q"]
        entry = validator.route(atlas["models"], float(label["Mach"]), float(label["eta"]))
        field, ci_net, config, _ = validator.load_p3_model(entry)
        p, q, ci_pred = validator.p3_predictor(field, ci_net, config)(y, float(label["Mach"]), float(label["alpha"]))
        mask = (np.abs(y) <= 12) & (np.abs(p_ref) >= .02 * np.max(np.abs(p_ref)))
        scale = phase_alignment(p, p_ref, y, mask)
        p *= scale; q *= scale
        predicted = fields_from_pq(y, p, q, float(label["alpha"]), float(label["Mach"]), ci_pred)
        reference = fields_from_pq(y, p_ref, q_ref, float(label["alpha"]), float(label["Mach"]), float(label["ci"]))
        predicted["p"] = p
        reference["p"] = p_ref
        display = np.abs(y) <= 12
        for col, (field_name, field_label) in enumerate((("p", "$\\hat p$"), ("v", "$\\hat v$"))):
            ax = axes[row, col]
            ref_values = reference[field_name]; pred_values = predicted[field_name]
            ax.plot(y[display], ref_values.real[display], color="#202124", lw=1.5, label="Reference Re")
            ax.plot(y[display], ref_values.imag[display], color="#202124", lw=1.2, ls="--", label="Reference Im")
            ax.plot(y[display], pred_values.real[display], color=PINN, lw=1.7, label="PINN Re")
            ax.plot(y[display], pred_values.imag[display], color=PINN_DARK, lw=1.6, ls="--", label="PINN Im")
            ax.set_ylabel(field_label)
            if row == 0:
                ax.set_title("Pressure" if col == 0 else "Transverse velocity")
            if row == 2: ax.set_xlabel("$y$")
            if col == 0:
                ax.text(.02, .94, f"{test_id} · {config['family']}\n{entry['chart']}", transform=ax.transAxes,
                        va="top", fontsize=11, color=GRAY)
            panel_label(ax, chr(ord("a") + 2 * row + col))
    axes[0, 1].legend(ncol=2, loc="best")
    fig.suptitle("P3 PINN modes and sealed TEST references for the three modal families", fontsize=16, weight="bold")
    return export_figure(fig, MAIN / "p3_three_family_mode_comparisons")


def p4_summary() -> list[Path]:
    root = ROOT / "results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3"
    configs = pd.read_csv(root / "P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv", dtype={"budget": str})
    points = pd.read_csv(root / "P4_POINTWISE_SPECTRAL_ERROR_BOUNDS_42000.csv", low_memory=False)
    names = {
        "PINN_direct_GPU": "PINN direct", "PINN_seeded_shooting": "PINN-seeded shooting",
        "random_seeded_shooting": "Random-seeded shooting",
    }
    colors = {"PINN_direct_GPU": PINN, "PINN_seeded_shooting": SEEDED, "random_seeded_shooting": RANDOM}
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.0), constrained_layout=True)
    summary = configs.groupby("method", as_index=False).agg(
        attempted=("n_attempted", "sum"), final_pass=("final_joint_pass", "sum"),
        original_pass=("original_joint_pass", "sum"), promoted=("rescoring_promoted", "sum"),
    )
    summary["success_rate"] = summary.final_pass / summary.attempted
    summary_path = TABLE_CSV / "p4_method_success_summary.csv"
    summary.to_csv(summary_path, index=False)
    order = ["PINN_direct_GPU", "PINN_seeded_shooting", "random_seeded_shooting"]
    ordered = summary.set_index("method").loc[order].reset_index()
    x = np.arange(3)
    bars = axes[0].bar(x, ordered.success_rate * 100, color=[colors[k] for k in order], width=.68,
                       hatch=["//", "xx", ".."], edgecolor=CLASSICAL, linewidth=.7)
    axes[0].set_xticks(x, [names[k] for k in order], rotation=18, ha="right")
    axes[0].set_ylim(85, 101); axes[0].set_ylabel("Final joint success (%)")
    axes[0].set_title("Joint spectral + modal success")
    for i, row in ordered.iterrows():
        axes[0].text(i, row.success_rate * 100 + .25, f"{int(row.final_pass):,}/{int(row.attempted):,}\n{row.success_rate:.1%}", ha="center", fontsize=11)
    panel_label(axes[0], "a")

    for method in order:
        values = np.sort(points.loc[points.method == method, "ci_error_nominal"].dropna().to_numpy())
        y = np.arange(1, len(values)+1) / len(values)
        axes[1].plot(values, y, color=colors[method], lw=1.5, label=names[method])
    axes[1].set_xscale("log"); axes[1].set(xlabel="$|\\Delta c_i|$", ylabel="Empirical CDF", title="Spectral error distribution")
    axes[1].legend(loc="lower right"); panel_label(axes[1], "b")

    budgets = ["680", "720", "800"]
    direct = configs[configs.method == "PINN_direct_GPU"].copy()
    seeded = configs[configs.method == "PINN_seeded_shooting"].copy()
    for method_frame, color, offset, label, marker in [(direct, PINN, -.12, "PINN direct", "o"), (seeded, SEEDED, .12, "PINN-seeded", "s")]:
        rates = method_frame.assign(rate=method_frame.final_joint_pass/method_frame.n_attempted).groupby("budget").rate.agg(["mean", "min", "max"]).reindex(budgets)
        xx = np.arange(3) + offset
        axes[2].errorbar(xx, rates["mean"]*100, yerr=[(rates["mean"]-rates["min"])*100, (rates["max"]-rates["mean"])*100],
                         fmt=marker + "-", color=color, capsize=3, label=label)
    axes[2].set_xticks(np.arange(3), budgets); axes[2].set(xlabel="Anchor budget", ylabel="Final joint success (%)", title="Budget and seed variability")
    axes[2].set_ylim(96, 100.2); axes[2].legend(); panel_label(axes[2], "c")
    fig.suptitle("P4 comparison across 42,000 evaluations", fontsize=16, weight="bold")
    return export_figure(fig, MAIN / "p4_method_success_and_spectral_error") + [summary_path]


def workflow_showcase() -> list[Path]:
    fig, ax = plt.subplots(figsize=(16.0, 4.8)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    stages = [
        ("P0", "Classical references\nTRAIN 720 · TEST 2,000", CLASSICAL),
        ("P1", "Single point\n5 physics-only PINNs", PINN),
        ("P2", "Fixed-$M$ branch\nphysics-only / hybrid", PINN_DARK),
        ("P3", "50-expert atlas\n1,984 / 2,000", PINN),
        ("P4", "Method comparison\n42,000 evaluations", SEEDED),
    ]
    xs = np.linspace(.02, .82, len(stages))
    for idx, ((part, text, color), x) in enumerate(zip(stages, xs)):
        add_box(ax, (x, .35), .16, .32, f"{part}\n{text}", color, fontsize=12)
        if idx < len(stages)-1: arrow(ax, (x+.16, .51), (xs[idx+1], .51))
    ax.text(.5, .87, "Compressible Kelvin-Helmholtz instability · subsonic branch", ha="center", fontsize=16, weight="bold")
    ax.text(.5, .13, "Frozen data · portable CPU inference · source-backed figures", ha="center", color=GRAY, fontsize=12)
    fig.tight_layout()
    return export_figure(fig, SHOWCASE / "p0_p4_workflow", pdf=False)


def scientific_tables() -> list[Path]:
    outputs: list[Path] = []
    p12 = p12_best()
    p12_summary = p12.groupby(["project", "variant"], as_index=False).agg(
        n=("ci_abs_error", "size"), ci_error_mean=("ci_abs_error", "mean"),
        ci_error_median=("ci_abs_error", "median"), ci_error_max=("ci_abs_error", "max"),
        p_rel_mean=("p_rel_l2_complex_optimal_gauge", "mean"),
        gamma_rel_mean=("gamma_rel_l2_full", "mean"),
    )
    p12_csv = TABLE_CSV / "p12_best_checkpoint_summary.csv"; p12_summary.to_csv(p12_csv, index=False); outputs.append(p12_csv)
    p12_tex = TABLE_TEX / "p12_best_checkpoint_summary.tex"; p12_summary.to_latex(p12_tex, index=False, float_format="%.6g", escape=False); outputs.append(p12_tex)

    _, _, results_path = p3_release_paths(); p3 = pd.read_csv(results_path)
    p3_summary = pd.DataFrame([{
        "n_test": len(p3), "joint_pass": int(p3.historical_six_threshold_pass.sum()),
        "joint_fail": int((~p3.historical_six_threshold_pass).sum()),
        "success_rate": float(p3.historical_six_threshold_pass.mean()),
        "ci_abs_error_median": float(p3.ci_abs_err.median()), "ci_abs_error_p95": float(p3.ci_abs_err.quantile(.95)),
        "p_rel_median": float(p3.p_rel.median()), "q_rel_median": float(p3.q_rel.median()),
    }])
    p3_csv = TABLE_CSV / "p3_sealed_test_summary.csv"; p3_summary.to_csv(p3_csv, index=False); outputs.append(p3_csv)
    p3_tex = TABLE_TEX / "p3_sealed_test_summary.tex"; p3_summary.to_latex(p3_tex, index=False, float_format="%.6g", escape=False); outputs.append(p3_tex)
    return outputs


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(paths: list[Path]) -> Path:
    rows = []
    for path in sorted(set(paths)):
        rows.append({
            "relative_path": path.relative_to(ROOT).as_posix(), "size_bytes": path.stat().st_size,
            "sha256": file_sha(path), "generator": "scripts/generate_figures/generate_core_assets.py",
        })
    destination = AUDIT / "GENERATED_CORE_ASSET_MANIFEST.csv"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return destination


def main() -> None:
    configure_style(); ensure_dirs()
    outputs: list[Path] = []
    for builder in (
        training_schematics, p0_spectral_landscape, p0_classical_mode,
        p0_refinement_maps, p2_spectral_branches, p2_error_heatmaps,
        p3_atlas_and_errors, p3_mode_comparisons, p4_summary,
        workflow_showcase, scientific_tables,
    ):
        created = builder(); outputs.extend(created)
        print(builder.__name__, len(created), flush=True)
    manifest = write_manifest(outputs)
    print(json.dumps({"status": "PASS", "generated_files": len(outputs), "manifest": str(manifest)}, indent=2))


if __name__ == "__main__":
    main()
