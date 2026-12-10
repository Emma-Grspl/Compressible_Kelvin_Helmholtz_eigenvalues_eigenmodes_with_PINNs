#!/usr/bin/env python3
"""Generate the P0 Blumen/classical-shooting overlay and validation tables.

This builder is deliberately read-only with respect to the imported literature
coordinates and shooting grids.  It extracts contours from the existing hybrid
shooting grid by linear interpolation, computes explicitly named diagnostics,
and exports title-bearing and title-free variants from the same plotting code.

No digitization error bars are drawn: the historical project contains neither
the source publication image used for point picking nor a pixel calibration or
repeat-picking record.  In particular, the undocumented ``+/- 0.01`` bars in a
legacy plotting script are not used.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[2]
BLUMEN_DIR = ROOT / "data/literature/blumen_1970/subsonic/digitized_isolines"
HYBRID_GRID = ROOT / "results/p0/blumen_overlay_validation/subsonic_hybrid_growth_map.csv"
PRIMARY_GRID = ROOT / "results/p0/blumen_overlay_validation/subsonic_primary_25x25_sensitivity_map.csv"
VALIDATION_DIR = ROOT / "validation/scientific/p0_blumen_overlay_validation"
MAIN_STEM = ROOT / "figures/main/p0_blumen_overlay_validation"
ARTICLE_STEM = ROOT / "figures/article/p0_blumen_overlay_validation_article"

EXPECTED_SOURCE_HASHES = {
    "0.00.csv": "375c86253ed67a88c529ee68bb36eb179572bd934a0422689d3a359dc7e2bc6d",
    "0.05.csv": "7f60bb3df9a4884998518b4e03007ad95c4c0e05ee0c85416d4190154e5a93c3",
    "0.10.csv": "83982acb9e59f3401cb25ec0f97a66f0557eaa3098ef83c62246d6f31e5fd074",
    "0.15.csv": "beb4502934d9722266f48bf1f01a8867e9b78cf65f47facb79337c2cfe8ebf68",
    "0.175.csv": "f871c762c5a9b2681c9247f100e42a45db945feedeebfcd8f4aa5f06361da6f7",
}
EXPECTED_COUNTS = {"0.00.csv": 74, "0.05.csv": 104, "0.10.csv": 97, "0.15.csv": 48, "0.175.csv": 28}
EXPECTED_HYBRID_HASH = "6be3e3f0905b4dc7d0d815eac554c62305dab01e9e42e1e4b2543f0e8b495f2e"
EXPECTED_PRIMARY_HASH = "59a0590275d1077d31275164466a61f4061ea99e769de6529b7b48e38ea0105b"
LEVELS = (0.0, 0.05, 0.10, 0.15, 0.175)
MARKERS = {0.0: "o", 0.05: "s", 0.10: "^", 0.15: "D", 0.175: "P"}
BLUMEN_COLOR = "#8A5A20"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_level(path: Path) -> float:
    return float(path.stem)


def load_blumen() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted(BLUMEN_DIR.glob("*.csv")):
        actual_hash = sha256(path)
        expected_hash = EXPECTED_SOURCE_HASHES.get(path.name)
        if actual_hash != expected_hash:
            raise ValueError(f"SHA256 mismatch for {path}: {actual_hash}")
        frame = (
            pd.read_csv(
                path,
                header=None,
                names=["Mach", "alpha"],
                sep=";",
                decimal=",",
                engine="python",
            )
            .apply(pd.to_numeric, errors="raise")
            .reset_index(drop=True)
        )
        if len(frame) != EXPECTED_COUNTS[path.name]:
            raise ValueError(f"Unexpected point count in {path}: {len(frame)}")
        frame.insert(0, "source_row", np.arange(1, len(frame) + 1, dtype=int))
        frame.insert(0, "source_file", path.name)
        frame.insert(0, "omega_i_level", parse_level(path))
        frames.append(frame)
    if len(frames) != 5:
        raise ValueError(f"Expected five Blumen files, found {len(frames)}")
    result = pd.concat(frames, ignore_index=True)
    if len(result) != 351:
        raise ValueError(f"Expected 351 Blumen coordinates, found {len(result)}")
    if not np.isfinite(result[["Mach", "alpha"]].to_numpy()).all():
        raise ValueError("Non-finite Blumen coordinate")
    return result


def load_grid(path: Path, expected_hash: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    if sha256(path) != expected_hash:
        raise ValueError(f"SHA256 mismatch for {path}")
    frame = pd.read_csv(path)
    required = {"Mach", "alpha", "omega_i"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns in {path}: {sorted(required - set(frame.columns))}")
    pivot = frame.pivot(index="alpha", columns="Mach", values="omega_i").sort_index().sort_index(axis=1)
    if pivot.isna().any().any():
        raise ValueError(f"Incomplete rectangular grid: {path}")
    return frame, pivot.columns.to_numpy(float), pivot.index.to_numpy(float), pivot.to_numpy(float)


def contour_polylines(machs: np.ndarray, alphas: np.ndarray, omega: np.ndarray, levels: Iterable[float]) -> dict[float, list[np.ndarray]]:
    mach_grid, alpha_grid = np.meshgrid(machs, alphas)
    figure, axis = plt.subplots()
    contour_set = axis.contour(mach_grid, alpha_grid, omega, levels=sorted(levels))
    result = {
        float(level): [np.asarray(segment, float) for segment in segments if len(segment) >= 2]
        for level, segments in zip(contour_set.levels, contour_set.allsegs)
    }
    plt.close(figure)
    return result


def point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    vector = end - start
    denominator = float(np.dot(vector, vector))
    if denominator == 0.0:
        return float(np.linalg.norm(point - start))
    fraction = float(np.clip(np.dot(point - start, vector) / denominator, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + fraction * vector)))


def point_polyline_distance(point: np.ndarray, polyline: np.ndarray) -> float:
    return min(point_segment_distance(point, polyline[index], polyline[index + 1]) for index in range(len(polyline) - 1))


def compute_point_metrics(blumen: pd.DataFrame, machs: np.ndarray, alphas: np.ndarray, omega: np.ndarray) -> pd.DataFrame:
    contours = contour_polylines(machs, alphas, omega, LEVELS[1:])
    interpolator = RegularGridInterpolator((alphas, machs), omega, method="linear", bounds_error=False, fill_value=np.nan)
    rows: list[dict[str, object]] = []
    for row in blumen.itertuples(index=False):
        level = float(row.omega_i_level)
        point = np.array([float(row.Mach), float(row.alpha)])
        predicted = float(interpolator([[point[1], point[0]]])[0])
        if np.isclose(level, 0.0):
            distance = abs(float(np.linalg.norm(point)) - 1.0)
            reference = "analytical neutral boundary M^2 + alpha^2 = 1"
        else:
            distance = min(point_polyline_distance(point, polyline) for polyline in contours[level])
            reference = "linear contour of validated 15x15 hybrid shooting grid"
        rows.append(
            {
                "omega_i_level": level,
                "source_file": row.source_file,
                "source_row": int(row.source_row),
                "Mach": point[0],
                "alpha": point[1],
                "shooting_omega_i_linear_interpolation": predicted,
                "absolute_growth_rate_residual": abs(predicted - level) if np.isfinite(predicted) else np.nan,
                "one_sided_contour_distance_M_alpha": distance,
                "distance_reference": reference,
            }
        )
    return pd.DataFrame(rows)


def summarize_metrics(points: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for level, group in points.groupby("omega_i_level", sort=True):
        distance = group["one_sided_contour_distance_M_alpha"].dropna().to_numpy(float)
        residual = group["absolute_growth_rate_residual"].dropna().to_numpy(float)
        rows.append(
            {
                "omega_i_level": float(level),
                "n_digitized_points": int(len(group)),
                "n_finite_growth_rate_residuals": int(len(residual)),
                "mean_absolute_growth_rate_residual": float(np.mean(residual)) if len(residual) else np.nan,
                "max_absolute_growth_rate_residual": float(np.max(residual)) if len(residual) else np.nan,
                "mean_contour_distance_M_alpha": float(np.mean(distance)),
                "median_contour_distance_M_alpha": float(np.median(distance)),
                "p95_contour_distance_M_alpha": float(np.quantile(distance, 0.95)),
                "max_contour_distance_M_alpha": float(np.max(distance)),
            }
        )
    return pd.DataFrame(rows)


def resample_polyline(polyline: np.ndarray, step: float = 5e-4) -> np.ndarray:
    segments = np.diff(polyline, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] == 0.0:
        return polyline[:1]
    samples = np.linspace(0.0, cumulative[-1], max(2, int(np.ceil(cumulative[-1] / step)) + 1))
    return np.column_stack([np.interp(samples, cumulative, polyline[:, dim]) for dim in range(2)])


def flatten_contours(polylines: list[np.ndarray]) -> np.ndarray:
    return np.vstack([resample_polyline(polyline) for polyline in polylines])


def symmetric_contour_distance(first: list[np.ndarray], second: list[np.ndarray]) -> dict[str, float]:
    a = flatten_contours(first)
    b = flatten_contours(second)
    a_to_b = cKDTree(b).query(a, k=1)[0]
    b_to_a = cKDTree(a).query(b, k=1)[0]
    combined = np.concatenate([a_to_b, b_to_a])
    return {
        "symmetric_mean_distance_M_alpha": float(np.mean(combined)),
        "symmetric_p95_distance_M_alpha": float(np.quantile(combined, 0.95)),
        "symmetric_Hausdorff_distance_M_alpha": float(max(np.max(a_to_b), np.max(b_to_a))),
    }


def compute_sensitivity(hybrid: tuple[np.ndarray, np.ndarray, np.ndarray], primary: tuple[np.ndarray, np.ndarray, np.ndarray]) -> pd.DataFrame:
    hybrid_m, hybrid_a, hybrid_w = hybrid
    primary_m, primary_a, primary_w = primary
    hybrid_contours = contour_polylines(hybrid_m, hybrid_a, hybrid_w, LEVELS[1:])
    primary_contours = contour_polylines(primary_m, primary_a, primary_w, LEVELS[1:])
    coarse_contours = contour_polylines(primary_m[::2], primary_a[::2], primary_w[::2, ::2], LEVELS[1:])
    rows = []
    for level in LEVELS[1:]:
        row = {"omega_i_level": level}
        row.update({f"hybrid15_vs_primary25_{key}": value for key, value in symmetric_contour_distance(hybrid_contours[level], primary_contours[level]).items()})
        row.update({f"primary13_vs_primary25_{key}": value for key, value in symmetric_contour_distance(coarse_contours[level], primary_contours[level]).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11.5,
            "axes.labelsize": 13.5,
            "axes.titlesize": 15.0,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "legend.fontsize": 11.5,
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "kh-article-subsonic-p0-blumen-overlay-v1",
        }
    )


def plot_overlay(blumen: pd.DataFrame, machs: np.ndarray, alphas: np.ndarray, omega: np.ndarray, output_stem: Path, with_title: bool) -> None:
    configure_style()
    figure, axis = plt.subplots(figsize=(7.55, 7.20 if with_title else 6.90))
    mach_grid, alpha_grid = np.meshgrid(machs, alphas)
    contour_set = axis.contour(
        mach_grid,
        alpha_grid,
        omega,
        levels=LEVELS[1:],
        colors="black",
        linewidths=1.75,
        linestyles="solid",
        zorder=2,
    )
    mach_line = np.linspace(0.0, 1.0, 1000)
    alpha_line = np.sqrt(np.clip(1.0 - mach_line**2, 0.0, None))
    axis.plot(mach_line, alpha_line, color="black", linestyle="--", linewidth=1.65, zorder=2)

    for level in LEVELS:
        group = blumen[np.isclose(blumen["omega_i_level"], level)]
        axis.scatter(
            group["Mach"],
            group["alpha"],
            marker=MARKERS[level],
            s=23 if level != 0.175 else 27,
            facecolors="white",
            edgecolors=BLUMEN_COLOR,
            linewidths=0.95,
            alpha=0.88,
            zorder=4,
        )

    source_handles = [
        Line2D([0], [0], color="black", linewidth=1.75, label="Classical shooting"),
        Line2D([0], [0], color="black", linewidth=1.65, linestyle="--", label="Neutral boundary"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=BLUMEN_COLOR, markeredgewidth=1.1, markersize=6.4, label="Blumen digitization"),
    ]
    level_handles = [
        Line2D([0], [0], marker=MARKERS[level], color="none", markerfacecolor="white", markeredgecolor=BLUMEN_COLOR, markeredgewidth=1.1, markersize=6.2, label=fr"$\omega_i={level:g}$")
        for level in LEVELS
    ]
    source_legend = figure.legend(
        handles=source_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.105),
        ncol=3,
        frameon=False,
        borderpad=0.2,
        handlelength=2.0,
        columnspacing=1.35,
    )
    figure.add_artist(source_legend)
    figure.legend(
        handles=level_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=5,
        frameon=False,
        borderpad=0.2,
        columnspacing=1.15,
        handletextpad=0.30,
    )

    axis.set_xlabel("Mach number, $M$")
    axis.set_ylabel(r"Wavenumber, $\alpha$")
    # Preserve the slightly out-of-domain digitized coordinates exactly and
    # keep them visible (minimum M=-0.001052, maximum M=1.004407).
    axis.set_xlim(-0.012, 1.012)
    axis.set_ylim(0.0, 1.02)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks(np.linspace(0.0, 1.0, 6))
    axis.set_yticks(np.linspace(0.0, 1.0, 6))
    axis.grid(True, color="#D7D7D7", linewidth=0.65, linestyle="--", zorder=0)
    if with_title:
        axis.set_title("Classical subsonic reference and digitized Blumen contours", pad=12)
    figure.subplots_adjust(
        left=0.135,
        right=0.985,
        bottom=0.245,
        top=0.895 if with_title else 0.975,
    )
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_stem.with_suffix(".pdf"),
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    figure.savefig(
        output_stem.with_suffix(".svg"),
        bbox_inches="tight",
        metadata={"Date": "2026-11-24"},
    )
    figure.savefig(output_stem.with_suffix(".png"), dpi=360, bbox_inches="tight")
    plt.close(figure)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    blumen = load_blumen()
    hybrid_frame, hybrid_m, hybrid_a, hybrid_w = load_grid(HYBRID_GRID, EXPECTED_HYBRID_HASH)
    primary_frame, primary_m, primary_a, primary_w = load_grid(PRIMARY_GRID, EXPECTED_PRIMARY_HASH)
    if (hybrid_frame["Mach"].nunique(), hybrid_frame["alpha"].nunique()) != (15, 15):
        raise ValueError("Hybrid shooting source is not the expected 15x15 grid")
    if (primary_frame["Mach"].nunique(), primary_frame["alpha"].nunique()) != (25, 25):
        raise ValueError("Primary sensitivity source is not the expected 25x25 grid")

    points = compute_point_metrics(blumen, hybrid_m, hybrid_a, hybrid_w)
    levels = summarize_metrics(points)
    sensitivity = compute_sensitivity((hybrid_m, hybrid_a, hybrid_w), (primary_m, primary_a, primary_w))
    points.to_csv(VALIDATION_DIR / "BLUMEN_CLASSICAL_POINT_METRICS.csv", index=False)
    levels.to_csv(VALIDATION_DIR / "BLUMEN_CLASSICAL_LEVEL_METRICS.csv", index=False)
    sensitivity.to_csv(VALIDATION_DIR / "CONTOUR_EXTRACTION_SENSITIVITY.csv", index=False)

    positive = points[points["omega_i_level"] > 0.0]
    summary = {
        "status": "PASS_WITHOUT_DIGITIZATION_ERROR_BARS",
        "digitized_points": int(len(blumen)),
        "levels_omega_i": list(LEVELS),
        "coordinate_convention": {"x": "Mach number M", "y": "wavenumber alpha", "units": "dimensionless"},
        "classical_source": {
            "path": str(HYBRID_GRID.relative_to(ROOT)),
            "sha256": sha256(HYBRID_GRID),
            "grid": "15 Mach x 15 alpha points",
            "contour_interpolation": "Matplotlib linear interpolation on the rectangular grid",
            "neutral_reference": "analytical boundary M^2 + alpha^2 = 1",
        },
        "comparison_metric": "one-sided Euclidean distance from each digitized Blumen point to the same-level classical contour in the raw dimensionless (M, alpha) plane",
        "all_levels_point_weighted_mean_contour_distance_M_alpha": float(points["one_sided_contour_distance_M_alpha"].mean()),
        "all_levels_point_weighted_median_contour_distance_M_alpha": float(points["one_sided_contour_distance_M_alpha"].median()),
        "all_levels_point_weighted_p95_contour_distance_M_alpha": float(points["one_sided_contour_distance_M_alpha"].quantile(0.95)),
        "all_levels_max_contour_distance_M_alpha": float(points["one_sided_contour_distance_M_alpha"].max()),
        "positive_levels_point_weighted_mean_contour_distance_M_alpha": float(positive["one_sided_contour_distance_M_alpha"].mean()),
        "positive_levels_mean_absolute_growth_rate_residual": float(positive["absolute_growth_rate_residual"].mean()),
        "digitization_uncertainty": {
            "status": "NOT_QUANTIFIED",
            "reason": "No source publication raster/page, pixel-coordinate export, axis-calibration record, curve-width measurement, or independent repeat-picking record was found locally.",
            "legacy_constant_plus_minus_0p01": "REJECTED_UNDOCUMENTED_ASSUMPTION",
            "bars_drawn": False,
        },
        "shooting_numerical_uncertainty": {
            "status": "REPORTED_SEPARATELY_NOT_PROPAGATED_AS_POINT_BARS",
            "note": "The imported grid is an existing validated historical result. Frozen P0 refinement diagnostics remain separate; no solver uncertainty is added to digitization uncertainty.",
        },
        "sensitivity_note": "Hybrid15-vs-primary25 distances combine solver-formulation and grid effects. Primary13-vs-primary25 distances isolate grid-coarsening sensitivity on the independent primary map; neither is a digitization error bar.",
    }
    (VALIDATION_DIR / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    plot_overlay(blumen, hybrid_m, hybrid_a, hybrid_w, MAIN_STEM, with_title=True)
    plot_overlay(blumen, hybrid_m, hybrid_a, hybrid_w, ARTICLE_STEM, with_title=False)

    export_rows = []
    for stem, variant in ((MAIN_STEM, "main_with_title"), (ARTICLE_STEM, "article_without_title")):
        for suffix in (".pdf", ".svg", ".png"):
            path = stem.with_suffix(suffix)
            export_rows.append(
                {
                    "variant": variant,
                    "path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "png_dpi": 360 if suffix == ".png" else "",
                }
            )
    write_csv(VALIDATION_DIR / "FIGURE_EXPORT_SHA256.csv", export_rows, ["variant", "path", "bytes", "sha256", "png_dpi"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
