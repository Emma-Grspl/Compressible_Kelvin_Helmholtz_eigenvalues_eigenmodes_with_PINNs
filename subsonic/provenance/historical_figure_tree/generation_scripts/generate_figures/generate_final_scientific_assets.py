#!/usr/bin/env python3
"""Generate source-backed P1 and supplementary scientific assets.

This script reads frozen exports only.  It performs no training, checkpoint
mutation, solver campaign, or full inference reevaluation.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import binned_statistic_2d

from generate_core_assets import (
    CLASSICAL, GRAY, PINN, PINN_DARK, RANDOM, SEEDED, ROOT,
    configure_style, export_figure, panel_label,
)

MAIN = ROOT / "figures/main"
ARTICLE = ROOT / "figures/article"
SUPP = ROOT / "figures/supplementary"
TABLE_CSV = ROOT / "tables/csv"
TABLE_TEX = ROOT / "tables/latex"
AUDIT = ROOT / "assets/full/audit_exports"
INTERMEDIATE = ROOT / "assets/full/intermediate_plot_data"
SEEDS = [1234, 2345, 3456, 4567, 5678]
PINKS = ["#6F1D52", "#96366E", PINN_DARK, PINN, "#EEA4CD"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1))]


def ensure_dirs() -> None:
    for path in (MAIN, ARTICLE, SUPP, TABLE_CSV, TABLE_TEX, AUDIT, INTERMEDIATE):
        path.mkdir(parents=True, exist_ok=True)


def p1_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trajectory = pd.read_csv(ROOT / "results/p1/fixed_M_alpha_snapshot/frozen_campaign/analysis/P1_FROZEN_2026-09-24_trajectory.csv")
    modal = pd.read_csv(ROOT / "results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv").query("project == 'P1'").copy()
    audit = pd.read_csv(ROOT / "results/p1/fixed_M_alpha_snapshot/frozen_campaign/analysis/p1_eigenpair_audit_10k_all_seeds.csv")
    assert trajectory.seed.tolist() == SEEDS and modal.seed.tolist() == SEEDS and audit.seed.tolist() == SEEDS
    return trajectory, modal, audit


def build_p1_seed_sensitivity(*, with_title: bool) -> plt.Figure:
    """Build the P1 seed figure from frozen tables only.

    The repository and article variants share this builder so that removing the
    title cannot change any scientific datum or plotted artist.
    """
    trajectory, modal, _ = p1_sources()
    ref = float(trajectory.ci_reference.iloc[0])
    figsize = (14.5, 7.2) if with_title else (7.2, 4.8)
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.set_layout_engine(None)
    x = np.arange(len(SEEDS))
    axes[0].axhline(ref, color=CLASSICAL, lw=2.5, label=f"Classical reference ($c_i={ref:.6f}$)")
    axes[0].scatter(x, modal.ci_pred, color=PINN, marker="o", s=80,
                    label="Retained PINN")
    axes[0].set_xticks(x, SEEDS)
    axes[0].set(xlabel="Seed", ylabel="Predicted $c_i$", title="Retained eigenvalues")
    panel_label(axes[0], "a")

    axes[1].scatter(x-.10, trajectory.best_ci_abs_error, color=PINN, marker="D", s=75,
                    label="Closest trajectory value")
    axes[1].scatter(x+.10, modal.ci_abs_error, color=PINN_DARK, marker="o", s=75,
                    label="Retained-model error")
    for i in x:
        axes[1].plot([i-.10,i+.10],[trajectory.best_ci_abs_error.iloc[i],modal.ci_abs_error.iloc[i]],color="#BDBDBD",lw=1)
    axes[1].set_yscale("log")
    axes[1].set_xticks(x,SEEDS)
    axes[1].set(xlabel="Seed", ylabel="Absolute error, $|\\Delta c_i|$", title="Trajectory vs retained model")
    panel_label(axes[1], "b")

    for ax in axes:
        ax.title.set_fontsize(14)
        ax.xaxis.label.set_fontsize(14)
        ax.yaxis.label.set_fontsize(14)
        ax.tick_params(axis="both", labelsize=12)

    handles_left, labels_left = axes[0].get_legend_handles_labels()
    handles_right, labels_right = axes[1].get_legend_handles_labels()
    legend_y = 0.035 if with_title else 0.025
    fig.legend(handles_left, labels_left, loc="lower center",
               bbox_to_anchor=(0.255, legend_y), ncol=1, frameon=True,
               fontsize=12, borderaxespad=0.0)
    fig.legend(handles_right, labels_right, loc="lower center",
               bbox_to_anchor=(0.755, legend_y), ncol=1, frameon=True,
               fontsize=12, borderaxespad=0.0)

    top = 0.82 if with_title else 0.91
    fig.subplots_adjust(left=0.085, right=0.985, top=top, bottom=0.29, wspace=0.30)
    if with_title:
        fig.suptitle("P1 fixed-point seed sensitivity", fontsize=17, weight="bold", y=0.965)
    return fig


def p1_seed_sensitivity() -> list[Path]:
    fig = build_p1_seed_sensitivity(with_title=True)
    return export_figure(fig, MAIN / "p1_seed_sensitivity", dpi=360)


def p1_seed_sensitivity_article() -> list[Path]:
    fig = build_p1_seed_sensitivity(with_title=False)
    return export_figure(fig, ARTICLE / "p1_seed_sensitivity_article", dpi=360)


def p1_modal_errors() -> list[Path]:
    _, modal, _ = p1_sources()
    metrics = [
        ("p_rel_l2_complex_optimal_gauge", "Pressure $e_p$"),
        ("gamma_rel_l2_full", "Riccati field $e_\\gamma$"),
        ("q_rel_l2_core", "Core $q$ error"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.5), constrained_layout=True)
    x = np.arange(len(SEEDS))
    for label, ax, (column, title) in zip("abc", axes, metrics):
        ax.bar(x, modal[column], color=PINKS, edgecolor=CLASSICAL, linewidth=.6, hatch=["//", "--", "xx", "..", "\\\\"])
        ax.set_xticks(x, SEEDS, rotation=25)
        ax.set_yscale("log")
        ax.set(xlabel="Seed", ylabel="Relative $L^2$ error", title=title)
        panel_label(ax, label)
    fig.suptitle("P1 independent modal errors at the selected checkpoints", fontsize=16, weight="bold")
    return export_figure(fig, SUPP / "p1_modal_errors")


def p1_physics_diagnostics() -> list[Path]:
    _, _, audit = p1_sources()
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.5), constrained_layout=True)
    specs = [
        ("pde_rmse_full", "Full-domain PDE RMSE"),
        ("F_pred_abs", "Matching residual $|F|$"),
        ("p_overlap_error_core", "Core pressure overlap error"),
    ]
    x = np.arange(len(SEEDS))
    for label, ax, (column, title) in zip("abc", axes, specs):
        ax.bar(x, audit[column], color=PINKS, edgecolor=CLASSICAL, linewidth=.6)
        ax.set_xticks(x, SEEDS, rotation=25)
        ax.set_yscale("log")
        ax.set(xlabel="Seed", ylabel="Frozen diagnostic value", title=title)
        panel_label(ax, label)
    fig.suptitle("P1 frozen physics and matching diagnostics at epoch 10,000", fontsize=16, weight="bold")
    return export_figure(fig, SUPP / "p1_physics_diagnostics")


def p1_training_history() -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8), constrained_layout=True)
    ref = 0.2673259130218
    rows = []
    for seed, color, ls in zip(SEEDS, PINKS, LINESTYLES):
        path = ROOT / f"results/p1/fixed_M_alpha_snapshot/frozen_campaign/runs_20k/seed_{seed}/history.csv"
        data = pd.read_csv(path)
        rows.append({"seed": seed, "n_rows": len(data), "epoch_min": int(data.epoch.min()), "epoch_max": int(data.epoch.max())})
        step = max(1, len(data) // 2500)
        sample = data.iloc[::step]
        axes[0].plot(sample.epoch, np.maximum(sample.loss, 1e-16), color=color, ls=ls, lw=1.4, label=str(seed))
        axes[1].plot(sample.epoch, sample.ci_mid, color=color, ls=ls, lw=1.4)
        audit_rows = data.dropna(subset=["audit_p_rel_l2_mean"])
        axes[2].plot(audit_rows.epoch, audit_rows.audit_p_rel_l2_mean, color=color, ls=ls, marker="o", ms=3, lw=1.2)
    axes[0].set_yscale("log"); axes[0].set(xlabel="Epoch", ylabel="Training loss", title="Recorded total loss")
    axes[0].legend(title="Seed", ncol=2)
    axes[1].axhline(ref, color=CLASSICAL, lw=2, label="Classical reference")
    axes[1].set(xlabel="Epoch", ylabel="$c_i$", title="Predicted fixed-point eigenvalue")
    axes[1].legend()
    axes[2].set_yscale("log"); axes[2].set(xlabel="Epoch", ylabel="Audit pressure relative $L^2$ error", title="Recorded modal audit")
    for label, ax in zip("abc", axes): panel_label(ax, label)
    fig.suptitle("P1 frozen training histories for the five physics-only seeds", fontsize=16, weight="bold")
    pd.DataFrame(rows).to_csv(INTERMEDIATE / "p1_training_history_provenance.csv", index=False)
    return export_figure(fig, SUPP / "p1_training_history")


def p0_local_continuity() -> list[Path]:
    source = ROOT / "results/uncertainty/jean_zay_final_run/CLASSICAL_CONTINUITY_V1/RESULTS/TEST_NEIGHBOR_EDGES.csv"
    data = pd.read_csv(source)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), constrained_layout=True)
    h = axes[0].hexbin(data.normalized_parameter_distance, data.delta_ci, gridsize=45, mincnt=1,
                       bins="log", cmap="Greys")
    axes[0].set(xlabel="Normalized parameter distance", ylabel="$|\\Delta c_i|$", title="Local spectral continuity")
    fig.colorbar(h, ax=axes[0], label="Edge count")
    h = axes[1].hexbin(data.normalized_parameter_distance, data.mode_pressure_shape_distance, gridsize=45,
                       mincnt=1, bins="log", cmap="Greys")
    axes[1].set(xlabel="Normalized parameter distance", ylabel="Pressure-mode shape distance", title="Local modal continuity")
    fig.colorbar(h, ax=axes[1], label="Edge count")
    for label, ax in zip("ab", axes): panel_label(ax, label)
    fig.suptitle("P0 local continuity over 6,789 sealed-TEST neighbor edges", fontsize=16, weight="bold")
    return export_figure(fig, SUPP / "p0_local_continuity")


def p0_refinement_ecdf() -> list[Path]:
    source = ROOT / "results/uncertainty/jean_zay_final_run/CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_ALL_2012.csv"
    data = pd.read_csv(source)
    specs = [("err_ci_reference_est", "$c_i$"), ("err_p_reference_est", "$p$"), ("err_v_reference_est", "$v$")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), constrained_layout=True)
    for label, ax, (column, name) in zip("abc", axes, specs):
        values = np.sort(-np.log10(np.maximum(data[column].to_numpy(float), np.finfo(float).tiny)))
        ax.plot(values, np.arange(1, len(values)+1)/len(values), color=CLASSICAL, lw=2)
        ax.set(xlabel=f"Estimated decimal digits for {name}", ylabel="Empirical CDF", title=f"Frozen {name} estimate")
        panel_label(ax, label)
    fig.suptitle("P0 empirical refinement-estimate distributions (2,012 references)", fontsize=16, weight="bold")
    return export_figure(fig, SUPP / "p0_refinement_ecdf")


def p2_seed_bands() -> list[Path]:
    data = pd.read_csv(ROOT / "results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv").query("project == 'P2'")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True, constrained_layout=True)
    for label, ax, (variant, title, color) in zip("ab", axes, [("physics_only", "Physics-only", PINN), ("hybrid", "Hybrid", PINN_DARK)]):
        subset = data[data.variant == variant]
        pivot = subset.pivot(index="alpha", columns="seed", values="ci_pred").sort_index()
        ref = subset.groupby("alpha").ci_ref.first().reindex(pivot.index)
        ax.plot(pivot.index, ref, color=CLASSICAL, lw=2.5, label="Classical reference")
        ax.fill_between(pivot.index, pivot.min(axis=1), pivot.max(axis=1), color=color, alpha=.22, label="Seed range")
        ax.plot(pivot.index, pivot.median(axis=1), color=color, lw=2.2, label="Seed median")
        ax.set(xlabel="$\\alpha$", title=title)
        ax.legend()
        panel_label(ax, label)
    axes[0].set_ylabel("$c_i$")
    fig.suptitle("P2 spectral prediction variability across five seeds", fontsize=16, weight="bold")
    return export_figure(fig, MAIN / "p2_seed_bands")


def p2_modal_error_ecdf() -> list[Path]:
    data = pd.read_csv(ROOT / "results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv").query("project == 'P2'")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), constrained_layout=True)
    for label, ax, (metric, title) in zip("ab", axes, [("ci_abs_error", "Spectral error"), ("p_rel_l2_complex_optimal_gauge", "Pressure modal error")]):
        for variant, color, ls, name in [("physics_only", PINN, "--", "Physics-only"), ("hybrid", PINN_DARK, "-", "Hybrid")]:
            values = np.sort(np.maximum(data.loc[data.variant == variant, metric].to_numpy(float), 1e-16))
            ax.plot(values, np.arange(1, len(values)+1)/len(values), color=color, ls=ls, lw=2.2, label=name)
        ax.set_xscale("log")
        ax.set(xlabel="$|\\Delta c_i|$" if metric == "ci_abs_error" else "Pressure relative $L^2$ error", ylabel="Empirical CDF", title=title)
        ax.legend(); panel_label(ax, label)
    fig.suptitle("P2 physics-only and hybrid frozen error distributions", fontsize=16, weight="bold")
    return export_figure(fig, SUPP / "p2_modal_error_ecdf")


def p2_anchor_influence() -> list[Path]:
    data = pd.read_csv(ROOT / "results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_paired_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), constrained_layout=True)
    for label, ax, (a, b, title) in zip("ab", axes, [
        ("ci_mae_physics", "ci_mae_hybrid", "Spectral MAE"),
        ("p_rel_mean_physics", "p_rel_mean_hybrid", "Mean pressure modal error"),
    ]):
        ranked = data.sort_values(b).reset_index(drop=True)
        for idx, row in ranked.iterrows():
            color=PINKS[SEEDS.index(int(row.seed))]
            ax.plot([0, 1], [row[a], row[b]], color=color, alpha=.8, marker="o", lw=1.8, label=str(int(row.seed)))
        ax.set_xticks([0, 1], ["Physics-only", "Hybrid"])
        ax.set_yscale("log")
        ax.set(ylabel="Frozen error", title=title)
        ax.legend(title="Seed",ncol=2,loc="best")
        panel_label(ax, label)
    fig.suptitle("P2 paired effect of classical-anchor supervision by seed", fontsize=16, weight="bold")
    return export_figure(fig, SUPP / "p2_anchor_influence")


def p3_results() -> pd.DataFrame:
    path = ROOT / "results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01/final_evaluation/SEALED_RESULTS.csv"
    return pd.read_csv(path)


def p3_routing() -> list[Path]:
    experts = pd.read_csv(ROOT / "data/p3/atlas_metadata/EXPERT_SUMMARY_50.tsv", sep="\t")
    colors = {"pQscaled": "#8ECAE6", "pq_etaaware": PINN, "pq_legacy": PINN_DARK}
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.1), constrained_layout=True)
    for _, row in experts.iterrows():
        axes[0].add_patch(Rectangle((row.mach_min, row.eta_min), row.mach_max-row.mach_min, row.eta_max-row.eta_min,
                                    facecolor=colors[row.family], edgecolor=CLASSICAL, alpha=.22, linewidth=.7))
    for family, color in colors.items(): axes[0].scatter([], [], marker="s", s=100, color=color, edgecolor=CLASSICAL, label=family)
    axes[0].set(xlim=(0,1), ylim=(0,1), xlabel="Mach $M$", ylabel="$\\eta$", title="Overlapping expert domains")
    axes[0].legend(title="Modal family")
    for family, group in experts.groupby("family"):
        axes[1].hist(group.best_epoch, bins=10, histtype="step", lw=2.2, color=colors[family], label=f"{family} (n={len(group)})")
    axes[1].set(xlabel="Selected best epoch", ylabel="Expert count", title="Checkpoint-selection distribution")
    axes[1].legend()
    for label, ax in zip("ab", axes): panel_label(ax, label)
    fig.suptitle("P3 atlas routing support: 50 experts in three modal families", fontsize=16, weight="bold")
    return export_figure(fig, MAIN / "p3_routing")


def p3_error_ecdf() -> list[Path]:
    data = p3_results()
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), constrained_layout=True)
    for label, ax, (metric, title, xlab) in zip("abc", axes, [
        ("ci_abs_err", "Spectral error", "$|\\Delta c_i|$"),
        ("p_rel", "Pressure modal error", "$e_p$"),
        ("gamma_rel", "Riccati-field error", "$e_\\gamma$"),
    ]):
        for passed, color, ls, name in [(True, PINN, "-", "Joint success"), (False, CLASSICAL, "--", "Joint failure")]:
            values = np.sort(np.maximum(data.loc[data.historical_six_threshold_pass.astype(bool) == passed, metric].to_numpy(float), 1e-16))
            ax.plot(values, np.arange(1,len(values)+1)/len(values), color=color, ls=ls, lw=2, label=f"{name} (n={len(values)})")
        ax.set_xscale("log"); ax.set(xlabel=xlab, ylabel="Empirical CDF", title=title); ax.legend(); panel_label(ax,label)
    fig.suptitle("P3 sealed-TEST error distributions by historical joint status", fontsize=16, weight="bold")
    return export_figure(fig, SUPP / "p3_error_ecdf")


P3_ANCHOR_BUDGET_SOURCE = ROOT / (
    "results/p3/c50_all17_campaigns/C50_N720_ANCHOR_BUDGET_ABLATION_V1/"
    "POSTTRAIN_AUDIT_V1_20261105/SCIENTIFIC_EVIDENCE_V1/METRIC_SUMMARIES.csv"
)


def p3_anchor_budget_data() -> pd.DataFrame:
    """Read and validate the frozen table used by both visual variants."""
    data = pd.read_csv(P3_ANCHOR_BUDGET_SOURCE)
    expected_columns = {
        "budget", "metric", "min", "median", "p95", "max", "failure_count",
    }
    expected_budgets = {600, 650, 720, 750, 800, 850}
    assert set(data.columns) == expected_columns
    assert len(data) == 36
    assert set(data["budget"].astype(int)) == expected_budgets
    assert {"ci_abs_err", "p_rel"}.issubset(set(data["metric"]))
    return data


def build_p3_anchor_budget_ablation(*, with_title: bool) -> plt.Figure:
    """Build repository and article layouts from the same frozen values."""
    data = p3_anchor_budget_data()
    figsize = (14.5, 5.8) if with_title else (7.2, 3.55)
    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=with_title)
    for metric, color, marker, name in [("ci_abs_err", PINN, "o", "$|\\Delta c_i|$"), ("p_rel", PINN_DARK, "s", "$e_p$")]:
        group = data[data.metric == metric].sort_values("budget")
        axes[0].plot(group.budget, group["median"], color=color, marker=marker,
                     lw=2.0 if with_title else 2.2,
                     ms=6.0 if with_title else 5.5, label=name)
        axes[0].fill_between(group.budget, group["median"], group.p95, color=color, alpha=.16)
    axes[0].set_yscale("log")
    axes[0].set(xlabel="TRAIN anchor budget", ylabel="Frozen error")
    if with_title:
        axes[0].set_title("Median to 95th-percentile envelope")
    if with_title:
        axes[0].legend()
    else:
        axes[0].legend(loc="lower left", frameon=True, handlelength=2.1,
                       borderpad=.45, labelspacing=.35)
    failures = data.groupby("budget", as_index=False).failure_count.max()
    axes[1].bar(failures.budget.astype(str), failures.failure_count, color=PINN,
                edgecolor=CLASSICAL, linewidth=None if with_title else .85)
    axes[1].set(xlabel="TRAIN anchor budget",
                ylabel="Maximum metric-specific failure count")
    if with_title:
        axes[1].set_title("Ablation failure count")
    for label, ax in zip("ab", axes):
        panel_label(ax, label)

    if with_title:
        fig.suptitle("P3 post-training anchor-budget ablation", fontsize=16, weight="bold")
    else:
        for ax in axes:
            ax.xaxis.label.set_fontsize(12.5)
            ax.yaxis.label.set_fontsize(12.5)
            ax.tick_params(axis="both", labelsize=11)
        fig.subplots_adjust(left=.105, right=.985, bottom=.20, top=.91, wspace=.38)
    return fig


def p3_anchor_budget_ablation() -> list[Path]:
    fig = build_p3_anchor_budget_ablation(with_title=True)
    return export_figure(fig, SUPP / "p3_anchor_budget_ablation")


def p3_anchor_budget_ablation_article() -> list[Path]:
    """Export the title-free article variant without touching supplementary files."""
    fig = build_p3_anchor_budget_ablation(with_title=False)
    stem = ARTICLE / "p3_anchor_budget_ablation_article"
    outputs = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    fig.savefig(outputs[0])
    fig.savefig(outputs[1], dpi=360)
    plt.close(fig)
    return outputs


def p4_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    root = ROOT / "results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3"
    return (pd.read_csv(root / "P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv"),
            pd.read_csv(root / "P4_POINTWISE_SPECTRAL_ERROR_BOUNDS_42000.csv", low_memory=False))


def p4_error_heatmaps() -> list[Path]:
    _, points = p4_sources()
    coords = p3_results()[["test_id", "Mach", "eta"]]
    data = points.merge(coords, on="test_id", how="left", validate="many_to_one")
    methods = [("PINN_direct_GPU", PINN, "PINN direct"), ("PINN_seeded_shooting", SEEDED, "PINN-seeded shooting"), ("random_seeded_shooting", RANDOM, "Random shooting")]
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), constrained_layout=True)
    for label, ax, (method, _, title) in zip("abc", axes, methods):
        sub = data[data.method == method]
        stat, xe, ye, _ = binned_statistic_2d(sub.Mach, sub.eta, sub.ci_error_nominal, statistic="median", bins=16, range=[[0,1],[0,1]])
        positive = sub.loc[sub.ci_error_nominal > 0, "ci_error_nominal"]
        mesh = ax.pcolormesh(xe, ye, np.ma.masked_invalid(stat.T), cmap="magma", norm=LogNorm(vmin=positive.quantile(.01), vmax=positive.quantile(.99)), shading="auto")
        ax.set(xlabel="Mach $M$", ylabel="$\\eta$", title=title)
        fig.colorbar(mesh, ax=ax, label="Median $|\\Delta c_i|$")
        panel_label(ax,label)
    fig.suptitle("P4 spectral-error maps from the 42,000 frozen evaluations", fontsize=16, weight="bold")
    return export_figure(fig, SUPP / "p4_error_heatmaps")


def p4_rescoring_transitions() -> list[Path]:
    configs, _ = p4_sources()
    summary = configs.groupby("method", as_index=False).agg(original=("original_joint_pass","sum"), promoted=("rescoring_promoted","sum"), final=("final_joint_pass","sum"), attempted=("n_attempted","sum"))
    order = ["PINN_direct_GPU", "PINN_seeded_shooting", "random_seeded_shooting"]
    names = ["PINN direct", "PINN-seeded shooting", "Random shooting"]
    colors = [PINN, SEEDED, RANDOM]
    s = summary.set_index("method").loc[order]
    x=np.arange(3)
    fig, ax=plt.subplots(figsize=(10.5,6.2), constrained_layout=True)
    ax.bar(x, s.original, color=colors, edgecolor=CLASSICAL, hatch="//", label="Original joint pass")
    ax.bar(x, s.promoted, bottom=s.original, color=colors, alpha=.42, edgecolor=CLASSICAL, hatch="xx", label="Promoted by frozen rescoring")
    ax.set_xticks(x,names,rotation=15,ha="right")
    ax.set(ylabel="Jointly successful evaluations", title="Original and rescored joint successes by method")
    ax.legend()
    for i,row in enumerate(s.itertuples()): ax.text(i,row.final+100,f"{int(row.final):,}/{int(row.attempted):,}",ha="center",fontsize=11)
    fig.suptitle("P4 frozen rescoring transitions: 834 promoted evaluations", fontsize=16, weight="bold")
    return export_figure(fig, MAIN / "p4_rescoring_transitions")


def p4_paired_methods() -> list[Path]:
    _, points = p4_sources()
    d = points[points.method == "PINN_direct_GPU"][["budget","seed","test_id","ci_error_nominal"]].rename(columns={"ci_error_nominal":"direct"})
    s = points[points.method == "PINN_seeded_shooting"][["budget","seed","test_id","ci_error_nominal"]].rename(columns={"ci_error_nominal":"seeded"})
    paired=d.merge(s,on=["budget","seed","test_id"],validate="one_to_one")
    fig, axes=plt.subplots(1,2,figsize=(14.5,5.8),constrained_layout=True)
    h=axes[0].hexbin(np.maximum(paired.direct,1e-16),np.maximum(paired.seeded,1e-16),xscale="log",yscale="log",gridsize=55,mincnt=1,bins="log",cmap="Greys")
    lo=min(paired.direct[paired.direct>0].min(),paired.seeded[paired.seeded>0].min()); hi=max(paired.direct.max(),paired.seeded.max())
    axes[0].plot([lo,hi],[lo,hi],color=CLASSICAL,ls="--",lw=1.5)
    axes[0].set(xlabel="PINN direct $|\\Delta c_i|$",ylabel="PINN-seeded shooting $|\\Delta c_i|$",title="Paired spectral errors")
    fig.colorbar(h,ax=axes[0],label="Pair count")
    ratio=np.log10(np.maximum(paired.seeded,1e-16)/np.maximum(paired.direct,1e-16))
    axes[1].hist(ratio,bins=80,color=SEEDED,edgecolor="white")
    axes[1].axvline(0,color=CLASSICAL,ls="--")
    axes[1].set(xlabel="$\\log_{10}(e_{seeded}/e_{direct})$",ylabel="Paired evaluations",title="Paired error-ratio distribution")
    for label,ax in zip("ab",axes): panel_label(ax,label)
    fig.suptitle("P4 paired comparison of PINN direct and PINN-seeded shooting",fontsize=16,weight="bold")
    paired.to_csv(INTERMEDIATE / "p4_direct_vs_seeded_paired_18000.csv",index=False)
    return export_figure(fig,SUPP / "p4_paired_methods")


def p4_budget_seed() -> list[Path]:
    configs,_=p4_sources()
    methods=[("PINN_direct_GPU",PINN,"o","PINN direct"),("PINN_seeded_shooting",SEEDED,"s","PINN-seeded shooting")]
    fig,axes=plt.subplots(1,2,figsize=(14.5,5.8),constrained_layout=True)
    for method,color,marker,name in methods:
        sub=configs[configs.method==method].copy(); sub["rate"]=100*sub.final_joint_pass/sub.n_attempted
        for seed,group in sub.groupby("seed"):
            axes[0].plot(group.budget,group.rate,color=color,alpha=.55,marker=marker,ls=LINESTYLES[SEEDS.index(int(seed))],label=name if seed==sub.seed.min() else None)
    categories=[("PINN_direct_GPU",PINN,"o","PINN direct"),("PINN_seeded_shooting",SEEDED,"s","PINN-seeded shooting"),("random_seeded_shooting",RANDOM,"^","Random shooting")]
    for xpos,(method,color,marker,name) in enumerate(categories):
        sub=configs[configs.method==method]
        offsets=np.linspace(-.14,.14,len(sub))
        axes[1].scatter(np.full(len(sub),xpos)+offsets,sub.rescoring_promoted,color=color,marker=marker,s=65,label=name)
    axes[0].set(xlabel="Budget",ylabel="Final joint success (%)",title="Joint success by budget and seed"); axes[0].legend()
    axes[1].set_xticks(range(3),[x[3] for x in categories],rotation=15,ha="right")
    axes[1].set(xlabel="Method",ylabel="Rescoring promotions",title="Promotions across 21 audited configurations"); axes[1].legend()
    for label,ax in zip("ab",axes): panel_label(ax,label)
    fig.suptitle("P4 budget and seed variability without scientific re-evaluation",fontsize=16,weight="bold")
    return export_figure(fig,SUPP / "p4_budget_seed")


def tables() -> list[Path]:
    outputs=[]
    trajectory,modal,audit=p1_sources()
    p1=trajectory.merge(modal[["seed","ci_pred","ci_abs_error","p_rel_l2_complex_optimal_gauge","gamma_rel_l2_full","q_rel_l2_core"]],on="seed",suffixes=("_trajectory","_selected"))
    p1=p1.merge(audit[["seed","pde_rmse_full","F_pred_abs","p_overlap_error_core"]],on="seed")
    for name,frame in [
        ("p1_seed_detailed_summary",p1),
        ("p3_expert_catalog_50",pd.read_csv(ROOT / "data/p3/atlas_metadata/EXPERT_SUMMARY_50.tsv",sep="\t")),
        ("p3_joint_failures_16",p3_results().loc[lambda x:~x.historical_six_threshold_pass.astype(bool)]),
    ]:
        csv_path=TABLE_CSV/f"{name}.csv"; tex_path=TABLE_TEX/f"{name}.tex"
        frame.to_csv(csv_path,index=False); frame.to_latex(tex_path,index=False,float_format="%.6g",escape=False,longtable=len(frame)>30)
        outputs.extend([csv_path,tex_path])
    configs,_=p4_sources()
    transitions=configs.assign(original_fail=lambda x:x.n_attempted-x.original_joint_pass,final_fail=lambda x:x.n_attempted-x.final_joint_pass)
    for name,frame in [("p4_rescoring_transitions_21",transitions),("p4_configuration_audit_21",configs)]:
        csv_path=TABLE_CSV/f"{name}.csv"; tex_path=TABLE_TEX/f"{name}.tex"
        frame.to_csv(csv_path,index=False); frame.to_latex(tex_path,index=False,float_format="%.6g",escape=False)
        outputs.extend([csv_path,tex_path])
    return outputs


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def write_manifest(paths: list[Path]) -> Path:
    rows=[{"relative_path":p.relative_to(ROOT).as_posix(),"size_bytes":p.stat().st_size,"sha256":sha256(p),"generator":"scripts/generate_figures/generate_final_scientific_assets.py"} for p in sorted(set(paths))]
    dest=AUDIT/"GENERATED_FINAL_SCIENTIFIC_ASSET_MANIFEST.csv"
    with dest.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return dest


def main() -> None:
    configure_style(); ensure_dirs(); outputs=[]
    builders=[p1_seed_sensitivity,p1_modal_errors,p1_physics_diagnostics,p1_training_history,
              p0_local_continuity,p0_refinement_ecdf,p2_seed_bands,p2_modal_error_ecdf,p2_anchor_influence,
              p3_routing,p3_error_ecdf,p3_anchor_budget_ablation,p4_error_heatmaps,p4_rescoring_transitions,
              p4_paired_methods,p4_budget_seed,tables]
    for builder in builders:
        created=builder(); outputs.extend(created); print(builder.__name__,len(created),flush=True)
    manifest=write_manifest(outputs)
    print(json.dumps({"status":"PASS","generated_files":len(outputs),"manifest":str(manifest)},indent=2))


if __name__ == "__main__":
    main()
