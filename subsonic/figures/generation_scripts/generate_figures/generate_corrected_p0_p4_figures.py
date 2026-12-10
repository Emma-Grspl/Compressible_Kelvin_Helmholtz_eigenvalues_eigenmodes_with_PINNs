#!/usr/bin/env python3
"""Generate the canonical and article P4/P0 figures from frozen results.

This script never runs a solver, training loop, or evaluation campaign.  It
reads the frozen P4 42,000-row audit and the frozen P0 2,012-row refinement
audit, checks their scientific invariants, and writes the three approved
canonical figures plus their title-free article variants.  No scientific
result is recomputed or modified.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "figures/main"
SUPPLEMENTARY = ROOT / "figures/supplementary"
ARTICLE = ROOT / "figures/article"
AUDIT = ROOT / "assets/full/audit_exports"
VALIDATION = ROOT / "validation/publication_figures_20261123"

P4_ROOT = ROOT / "results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3"
P4_POINTS = P4_ROOT / "P4_POINTWISE_SPECTRAL_ERROR_BOUNDS_42000.csv"
P4_CONFIGS = P4_ROOT / "P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv"
P0_REFINEMENT = ROOT / "results/uncertainty/jean_zay_final_run/CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_ALL_2012.csv"
P0_STATUS = P0_REFINEMENT.with_name("CLASSICAL_REFINEMENT_STATUS.json")

CLASSICAL = "#111111"
PINN = "#D45A9E"
SEEDED = "#009E73"
RANDOM = "#0072B2"
GRAY = "#73777C"
LIGHT_GRAY = "#D9DDE2"

METHODS = ["PINN_direct_GPU", "PINN_seeded_shooting", "random_seeded_shooting"]
NAMES = {
    "PINN_direct_GPU": "PINN direct",
    "PINN_seeded_shooting": "PINN-seeded shooting",
    "random_seeded_shooting": "Random shooting",
}
COLORS = {
    "PINN_direct_GPU": PINN,
    "PINN_seeded_shooting": SEEDED,
    "random_seeded_shooting": RANDOM,
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11.0,
            "axes.titlesize": 12.0,
            "axes.labelsize": 13.0,
            "legend.fontsize": 12.0,
            "xtick.labelsize": 11.0,
            "ytick.labelsize": 11.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": LIGHT_GRAY,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.75,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.12, 1.03, label, transform=ax.transAxes, weight="bold", fontsize=13, va="bottom")


def export(fig: plt.Figure, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = [stem.with_suffix(suffix) for suffix in (".pdf", ".svg", ".png")]
    fig.savefig(outputs[0])
    fig.savefig(outputs[1])
    fig.savefig(outputs[2], dpi=360)
    plt.close(fig)
    return outputs


def load_and_audit() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    source_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in (P4_POINTS, P4_CONFIGS, P0_REFINEMENT, P0_STATUS)}
    points = pd.read_csv(P4_POINTS, low_memory=False)
    configs = pd.read_csv(P4_CONFIGS)
    refinement = pd.read_csv(P0_REFINEMENT)

    if len(points) != 42_000 or len(configs) != 21 or len(refinement) != 2_012:
        raise ValueError("Frozen source cardinality mismatch")
    if set(points["method"].unique()) != set(METHODS):
        raise ValueError("Unexpected P4 method set")
    if int(configs["n_attempted"].sum()) != 42_000:
        raise ValueError("P4 attempted total is not 42,000")
    if int(configs["rescoring_promoted"].sum()) != 834:
        raise ValueError("P4 promotion total is not 834")

    selected_parts: list[pd.DataFrame] = []
    for method in METHODS:
        subset = points[(points.method == method) & (points.seed == 2345)].copy()
        if method != "random_seeded_shooting":
            subset = subset[subset.budget == 720]
        if len(subset) != 2_000 or subset.test_id.nunique() != 2_000:
            raise ValueError(f"Selected P4 configuration incomplete: {method}")
        selected_parts.append(subset)
    id_sets = [set(frame.test_id) for frame in selected_parts]
    if not (id_sets[0] == id_sets[1] == id_sets[2]):
        raise ValueError("Selected P4 configurations do not share all TEST identifiers")
    selected = pd.concat(selected_parts, ignore_index=True)
    ref_spread = selected.pivot(index="test_id", columns="method", values="ci_ref_frozen").max(axis=1) - selected.pivot(index="test_id", columns="method", values="ci_ref_frozen").min(axis=1)
    if float(ref_spread.abs().max()) != 0.0:
        raise ValueError("Classical references disagree across selected P4 methods")
    recomputed = (selected.ci_pred - selected.ci_ref_frozen).abs()
    max_error_disagreement = float((recomputed - selected.ci_error_nominal).abs().max())
    if max_error_disagreement > 5e-15:
        raise ValueError("Stored P4 spectral errors disagree with ci_pred and ci_ref_frozen")

    ci_pair_recomputed = (refinement.ci_R0 - refinement.ci_R1).abs()
    pair_disagreement = float((ci_pair_recomputed - refinement.delta_ci_R0_R1).abs().max())
    ref_est_recomputed = refinement[["delta_ci_R0_R1", "delta_ci_R0_R2"]].max(axis=1)
    ref_est_disagreement = float((ref_est_recomputed - refinement.err_ci_reference_est).abs().max())
    if pair_disagreement > 5e-16 or ref_est_disagreement > 5e-16:
        raise ValueError("P0 stored spectral refinement fields fail recomputation")

    pair_columns = {
        "spectral": ("delta_ci_R0_R1", "delta_ci_R1_R2"),
        "pressure": ("err_p_R0_R1", "err_p_R1_R2"),
        "velocity": ("err_v_R0_R1", "err_v_R1_R2"),
    }
    p0_stats: dict[str, object] = {}
    for quantity, columns in pair_columns.items():
        p0_stats[quantity] = {
            column: {
                "exact_zero_count": int((refinement[column] == 0).sum()),
                "positive_count": int((refinement[column] > 0).sum()),
                "minimum_positive": float(refinement.loc[refinement[column] > 0, column].min()),
                "maximum": float(refinement[column].max()),
            }
            for column in columns
        }
        p0_stats[quantity]["fraction_R1_R2_below_R0_R1"] = float((refinement[columns[1]] < refinement[columns[0]]).mean())
        p0_stats[quantity]["equal_pairwise_count"] = int((refinement[columns[1]] == refinement[columns[0]]).sum())

    method_summary = (
        configs.groupby("method", as_index=False)
        .agg(
            attempted=("n_attempted", "sum"),
            original=("original_joint_pass", "sum"),
            promoted=("rescoring_promoted", "sum"),
            final=("final_joint_pass", "sum"),
        )
        .set_index("method")
        .loc[METHODS]
        .reset_index()
    )
    audit = {
        "status": "PASS",
        "sources_sha256_before_generation": source_hashes,
        "p4": {
            "rows": len(points),
            "configurations": len(configs),
            "selected_protocol": {
                "direct_and_pinn_seeded_budget": 720,
                "seed_all_methods": 2345,
                "random_budget": "NOT_APPLICABLE",
                "shared_test_ids": len(id_sets[0]),
                "rationale": "median frozen anchor budget and a seed shared by all methods; no pooling across seeds or budgets",
            },
            "max_ci_ref_spread_across_selected_methods": float(ref_spread.abs().max()),
            "max_abs_stored_vs_recomputed_ci_error": max_error_disagreement,
            "promotions_total": int(method_summary.promoted.sum()),
            "method_summary": method_summary.to_dict(orient="records"),
        },
        "p0": {
            "rows": len(refinement),
            "test_rows": int((refinement.kind == "TEST").sum()),
            "p1_rows": int((refinement.kind == "P1").sum()),
            "p2_rows": int((refinement.kind == "P2").sum()),
            "max_abs_delta_ci_R0_R1_recomputation_disagreement": pair_disagreement,
            "max_abs_err_ci_reference_est_recomputation_disagreement": ref_est_disagreement,
            "pairwise_statistics": p0_stats,
            "interpretation": "empirical sensitivity to the three frozen tolerance levels, not a formal convergence-order estimate",
        },
    }
    return points, configs, refinement, audit


def selected_p4(points: pd.DataFrame) -> pd.DataFrame:
    mask = (points.seed == 2345) & (
        ((points.method != "random_seeded_shooting") & (points.budget == 720))
        | (points.method == "random_seeded_shooting")
    )
    return points.loc[mask].copy()


def p4_method_reference(
    points: pd.DataFrame,
    configs: pd.DataFrame,
    stem: Path,
    *,
    with_title: bool,
    article: bool,
) -> list[Path]:
    selected = selected_p4(points)
    summary = (
        configs.groupby("method", as_index=False)
        .agg(attempted=("n_attempted", "sum"), final=("final_joint_pass", "sum"))
        .set_index("method")
        .loc[METHODS]
    )
    summary["rate"] = 100 * summary.final / summary.attempted

    fig, axes = plt.subplots(
        2,
        2,
        figsize=((7.2, 8.5) if article else (12.4, 9.2)),
        constrained_layout=not article,
    )
    if article:
        fig.subplots_adjust(left=0.10, right=0.98, top=0.88, bottom=0.14, wspace=0.42, hspace=0.43)
    else:
        fig.get_layout_engine().set(rect=(0.0, 0.055, 1.0, 0.95))
    axes = axes.ravel()
    x = np.arange(3)
    bars = axes[0].bar(x, summary.rate, color=[COLORS[m] for m in METHODS], edgecolor=CLASSICAL, linewidth=0.8, width=0.68)
    axes[0].set_xticks(x, [NAMES[m] for m in METHODS], rotation=13, ha="right")
    axes[0].set_ylim(85, 101.2)
    axes[0].set_ylabel("Final joint success (%)")
    axes[0].set_title("Success relative to the classical reference")
    label_y = [98.6, 98.6, 88.7]
    for index, (bar, method) in enumerate(zip(bars, METHODS)):
        row = summary.loc[method]
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            label_y[index],
            f"{int(row.final):,}\nof {int(row.attempted):,}\n{row.rate:.1f}%",
            ha="center",
            va="top",
            fontsize=11,
        )
    panel_label(axes[0], "a")

    values = selected[["ci_ref_frozen", "ci_pred"]].to_numpy(float)
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    pad = max((hi - lo) * 0.04, 1e-4)
    axes[1].plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=CLASSICAL, lw=1.8, label="Classical reference: $y=x$", zorder=5)
    for method in METHODS:
        sub = selected[selected.method == method]
        axes[1].scatter(sub.ci_ref_frozen, sub.ci_pred, s=11, alpha=0.30, color=COLORS[method], edgecolors="none", label=NAMES[method])
    axes[1].set_xlim(lo - pad, hi + pad)
    axes[1].set_ylim(lo - pad, hi + pad)
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].set_xlabel("Classical $c_i$")
    axes[1].set_ylabel("Predicted $c_i$")
    axes[1].set_title("Matched TEST predictions")
    prediction_handles, prediction_labels = axes[1].get_legend_handles_labels()
    if not article:
        axes[1].legend(loc="upper left", frameon=True)
    panel_label(axes[1], "b")

    for method in METHODS:
        vals = np.sort(selected.loc[selected.method == method, "ci_error_nominal"].dropna().to_numpy(float))
        positive = vals[vals > 0]
        y = (len(vals) - len(positive) + np.arange(1, len(positive) + 1)) / len(vals)
        axes[2].plot(positive, y, color=COLORS[method], lw=2.0, label=NAMES[method])
    axes[2].set_xscale("log")
    axes[2].set_xlabel(r"$|\Delta c_i|=|c_i^{\mathrm{method}}-c_i^{\mathrm{classical}}|$")
    axes[2].set_ylabel("Empirical CDF")
    axes[2].set_title("Spectral error relative to classical")
    if not article:
        axes[2].legend(loc="lower right")
    panel_label(axes[2], "c")

    marker_for_seed = {1234: "o", 2345: "s", 3456: "^"}
    for method in METHODS[:2]:
        sub = configs[configs.method == method].copy()
        sub["rate"] = 100 * sub.final_joint_pass / sub.n_attempted
        for seed, group in sub.groupby("seed"):
            group = group.sort_values("budget")
            axes[3].plot(group.budget, group.rate, color=COLORS[method], marker=marker_for_seed[int(seed)], lw=1.4, alpha=0.82, label=f"{NAMES[method]}, seed {int(seed)}")
    axes[3].set_xlabel("Anchor budget")
    axes[3].set_ylabel("Final joint success (%)")
    axes[3].set_ylim(96, 100.2)
    axes[3].set_title("Frozen budget and seed variability")
    compact_handles = [
        Line2D([0], [0], color=PINN, lw=2, label="PINN direct"),
        Line2D([0], [0], color=SEEDED, lw=2, label="PINN-seeded"),
        Line2D([0], [0], color=GRAY, marker="o", lw=0, label="seed 1234"),
        Line2D([0], [0], color=GRAY, marker="s", lw=0, label="seed 2345"),
        Line2D([0], [0], color=GRAY, marker="^", lw=0, label="seed 3456"),
    ]
    if article:
        axes[3].legend(handles=compact_handles[2:], loc="lower right", fontsize=12.0)
    else:
        axes[3].legend(handles=compact_handles, loc="lower right", ncol=2, fontsize=12.0)
    panel_label(axes[3], "d")

    if with_title:
        fig.suptitle("P4 method comparison against the classical eigenvalue reference", fontsize=15, weight="bold")
    if article:
        for ax in axes:
            for text in ax.texts:
                if text.get_text() in {"a", "b", "c", "d"} and text.get_weight() == "bold":
                    text.set_position((-0.16, 1.07))
        fig.legend(
            prediction_handles,
            prediction_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=2,
            fontsize=12.0,
            frameon=True,
        )
    fig.text(0.5, 0.008, "Matched protocol in panels (b-c): 2,000 shared TEST IDs, seed 2345; budget 720 for anchor-based methods; random shooting has no anchor budget.", ha="center", fontsize=11.0)
    return export(fig, stem)


def p4_rescoring(configs: pd.DataFrame, stem: Path, *, with_title: bool, article: bool) -> list[Path]:
    summary = (
        configs.groupby("method", as_index=False)
        .agg(
            attempted=("n_attempted", "sum"),
            original=("original_joint_pass", "sum"),
            promoted=("rescoring_promoted", "sum"),
            final=("final_joint_pass", "sum"),
        )
        .set_index("method")
        .loc[METHODS]
    )
    summary["original_pct"] = 100 * summary.original / summary.attempted
    summary["promotion_pct"] = 100 * summary.promoted / summary.attempted
    summary["final_pct"] = 100 * summary.final / summary.attempted

    fig, ax = plt.subplots(figsize=((7.2, 5.8) if article else (8.4, 6.8)), constrained_layout=True)
    x = np.arange(3)
    colors = [COLORS[m] for m in METHODS]
    ax.bar(x, summary.original_pct, color=colors, edgecolor=CLASSICAL, linewidth=0.9, label="Initial joint success")
    ax.bar(x, summary.promotion_pct, bottom=summary.original_pct, color=colors, alpha=0.42, edgecolor=CLASSICAL, linewidth=0.9, hatch="///", label="Promoted by frozen rescoring")
    ax.set_xticks(x, [NAMES[m] for m in METHODS], rotation=12, ha="right")
    ax.set_ylim(82, 102.2)
    ax.set_ylabel("Successful evaluations (%)")
    if with_title:
        ax.set_title("Initial success, rescoring promotions, and final success")
    for i, method in enumerate(METHODS):
        row = summary.loc[method]
        ax.text(i, row.original_pct - 0.5, f"Initial: {int(row.original):,}", ha="center", va="top", fontsize=11, color="white" if method != "PINN_direct_GPU" else CLASSICAL, weight="bold")
        ax.text(i, row.final_pct + 0.22, f"+{int(row.promoted):,} promoted\nFinal: {int(row.final):,}/{int(row.attempted):,} ({row.final_pct:.1f}%)", ha="center", va="bottom", fontsize=11)
    ax.legend(loc="lower left", frameon=True)
    if with_title:
        fig.suptitle("P4 frozen rescoring transitions: 834 promotions", fontsize=15, weight="bold")
    return export(fig, stem)


def refinement_ecdf(ax: plt.Axes, frame: pd.DataFrame, column: str, *, label: str, color: str, linestyle: str) -> int:
    values = frame[column].to_numpy(float)
    zero_count = int((values == 0).sum())
    positive = np.sort(values[values > 0])
    y = (zero_count + np.arange(1, len(positive) + 1)) / len(values)
    ax.plot(positive, y, color=color, ls=linestyle, lw=2.0, label=label)
    return zero_count


def p0_refinement(refinement: pd.DataFrame, stem: Path, *, with_title: bool, article: bool) -> list[Path]:
    specs = [
        ("delta_ci_R0_R1", "delta_ci_R1_R2", r"$|c_i^{(a)}-c_i^{(b)}|$", "Spectral difference"),
        ("err_p_R0_R1", "err_p_R1_R2", r"Relative $L^2$ pressure difference", "Pressure-mode difference"),
        ("err_v_R0_R1", "err_v_R1_R2", r"Relative $L^2$ transverse-velocity difference", "Velocity-mode difference"),
    ]
    if article:
        fig, axes = plt.subplots(3, 1, figsize=(7.2, 9.2), constrained_layout=True)
        fig.get_layout_engine().set(rect=(0.0, 0.01, 1.0, 0.99))
    else:
        fig, axes = plt.subplots(1, 3, figsize=(13.0, 5.2), constrained_layout=True)
        fig.get_layout_engine().set(rect=(0.0, 0.02, 1.0, 0.84))
    for label, ax, (r01, r12, xlabel, title) in zip("abc", axes, specs):
        zeros_01 = refinement_ecdf(ax, refinement, r01, label="R0-R1", color=CLASSICAL, linestyle="-")
        zeros_12 = refinement_ecdf(ax, refinement, r12, label="R1-R2", color=GRAY, linestyle="--")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Empirical CDF")
        ax.set_title(title)
        ax.legend(loc="lower right")
        if zeros_01 or zeros_12:
            ax.text(0.03, 0.97, f"Exact zeros (not placed on log axis)\nR0-R1: {zeros_01:,} / 2,012\nR1-R2: {zeros_12:,} / 2,012", transform=ax.transAxes, va="top", fontsize=10.5, bbox={"facecolor": "white", "edgecolor": LIGHT_GRAY, "alpha": 0.92})
        panel_label(ax, label)
    if with_title:
        fig.suptitle(
            "P0 empirical sensitivity to frozen R0/R1/R2 refinement levels (2,012 references)",
            fontsize=15,
            weight="bold",
            y=0.985,
        )
    return export(fig, stem)


def write_manifest(outputs: list[Path], audit: dict[str, object]) -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    audit["sources_sha256_after_generation"] = {
        str(path.relative_to(ROOT)): sha256(path) for path in (P4_POINTS, P4_CONFIGS, P0_REFINEMENT, P0_STATUS)
    }
    audit["frozen_sources_unchanged"] = audit["sources_sha256_before_generation"] == audit["sources_sha256_after_generation"]
    if not audit["frozen_sources_unchanged"]:
        raise RuntimeError("A frozen source changed during figure generation")
    (VALIDATION / "CANONICAL_P0_P4_INTEGRATION_AUDIT.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (AUDIT / "CORRECTED_P0_P4_ASSET_MANIFEST.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in sorted(outputs):
            writer.writerow({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)})


def refresh_article_manifest() -> None:
    corrected = {
        "p0_refinement_ecdf_article",
        "p4_method_success_and_spectral_error_article",
        "p4_rescoring_transitions_article",
    }
    path = ARTICLE / "audit/ARTICLE_FIGURE_MANIFEST.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for output in sorted(ARTICLE.iterdir()):
        if output.suffix not in {".pdf", ".svg", ".png"}:
            continue
        generator = (
            "scripts/generate_figures/generate_corrected_p0_p4_figures.py"
            if output.stem in corrected
            else "scripts/generate_figures/generate_article_figures.py"
        )
        rows.append(
            {
                "relative_path": str(output.relative_to(ROOT)),
                "size_bytes": output.stat().st_size,
                "sha256": sha256(output),
                "generator": generator,
            }
        )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    configure_style()
    for directory in (MAIN, SUPPLEMENTARY, ARTICLE, AUDIT, VALIDATION):
        directory.mkdir(parents=True, exist_ok=True)
    points, configs, refinement, audit = load_and_audit()
    outputs = []
    outputs.extend(p4_method_reference(points, configs, MAIN / "p4_method_success_and_spectral_error", with_title=True, article=False))
    outputs.extend(p4_rescoring(configs, MAIN / "p4_rescoring_transitions", with_title=True, article=False))
    outputs.extend(p0_refinement(refinement, SUPPLEMENTARY / "p0_refinement_ecdf", with_title=True, article=False))
    outputs.extend(p4_method_reference(points, configs, ARTICLE / "p4_method_success_and_spectral_error_article", with_title=False, article=True))
    outputs.extend(p4_rescoring(configs, ARTICLE / "p4_rescoring_transitions_article", with_title=False, article=True))
    outputs.extend(p0_refinement(refinement, ARTICLE / "p0_refinement_ecdf_article", with_title=False, article=True))
    write_manifest(outputs, audit)
    refresh_article_manifest()
    print(f"PASS generated {len(outputs)} canonical/article files from frozen P4/P0 audits")


if __name__ == "__main__":
    main()
