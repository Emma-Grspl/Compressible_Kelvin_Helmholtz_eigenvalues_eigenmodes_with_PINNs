#!/usr/bin/env python3
"""Generate title-free article variants from the existing scientific builders.

The script imports the canonical builders and changes presentation only:
figure size, typography, concise panel descriptors, legends, and the presence
of the main title. Scientific arrays, axes limits, metrics, and source files are
not modified. The default two-column profile is provisional until a journal
template is selected.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
ARTICLE = ROOT / "figures/article"
AUDIT = ARTICLE / "audit"
INTERMEDIATE = AUDIT / "intermediate"

PINN = "#D45A9E"
PINN_DARK = "#9E3D78"
CLASSICAL = "#111111"
SEEDED = "#009E73"
RANDOM = "#0072B2"

PROFILES: dict[str, dict[str, Any]] = {
    "one-column": {
        "width_in": 3.5,
        "status": "JOURNAL_TEMPLATE_PENDING",
        "intended_use": "Simple single-panel figures only; none of the ten selected figures is exported with this profile by default.",
    },
    "two-column": {
        "width_in": 7.2,
        "status": "JOURNAL_TEMPLATE_PENDING",
        "intended_use": "Provisional full-width manuscript figures pending the journal template.",
    },
}

FIGURES: dict[str, dict[str, Any]] = {
    "GEN-01": {"builder_module": "core", "builder": "training_schematics", "stem": "training_schematics_p1_p2_p3", "height_in": 8.7},
    "P0-01": {"builder_module": "core", "builder": "p0_spectral_landscape", "stem": "p0_classical_spectral_landscape", "height_in": 3.75},
    "P1-01": {"builder_module": "final", "builder": "p1_seed_sensitivity_article", "stem": "p1_seed_sensitivity", "height_in": 4.8},
    "P2-01": {"builder_module": "core", "builder": "p2_spectral_branches", "stem": "p2_best_spectral_branches", "height_in": 4.8},
    "P3-04": {"builder_module": "final", "builder": "p3_routing", "stem": "p3_routing", "height_in": 4.15},
    "P3-01": {"builder_module": "core", "builder": "p3_atlas_and_errors", "stem": "p3_atlas_coverage_and_test_errors", "height_in": 4.0},
    "P3-02": {"builder_module": "core", "builder": "p3_mode_comparisons", "stem": "p3_three_family_mode_comparisons", "height_in": 7.0},
}

# These approved variants have a separate frozen-data generator and must never
# be overwritten by the legacy generic builders in this module.
APPROVED_CORRECTED_FIGURES: dict[str, dict[str, Any]] = {
    "P0-05": {"builder_module": "corrected_p0_p4", "builder": "p0_refinement_ecdf", "stem": "p0_refinement_ecdf", "height_in": 9.2},
    "P4-01": {"builder_module": "corrected_p0_p4", "builder": "p4_method_success_and_spectral_error", "stem": "p4_method_success_and_spectral_error", "height_in": 8.5},
    "P4-04": {"builder_module": "corrected_p0_p4", "builder": "p4_rescoring_transitions", "stem": "p4_rescoring_transitions", "height_in": 5.8},
}

CANONICAL_DIR = {
    asset_id: ROOT / "figures/main" / spec["stem"] for asset_id, spec in FIGURES.items()
}

EXPECTED_COLORS = {
    "GEN-01": {CLASSICAL, PINN, PINN_DARK},
    "P0-01": {"#202124"},
    "P1-01": {CLASSICAL, PINN, PINN_DARK},
    "P2-01": {"#202124", PINN, PINN_DARK},
    "P3-04": {CLASSICAL, PINN, PINN_DARK},
    "P3-01": {"#202124"},
    "P3-02": {"#202124", PINN, PINN_DARK},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hashes() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for asset_id, stem in CANONICAL_DIR.items():
        for suffix in (".pdf", ".svg", ".png"):
            path = stem.with_suffix(suffix)
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.append({
                "asset_id": asset_id,
                "relative_path": path.relative_to(ROOT).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    return rows


def _array_payload(value: Any) -> dict[str, Any]:
    array = np.ma.asarray(value)
    data = np.asarray(np.ma.filled(array, np.nan))
    return {
        "shape": list(data.shape),
        "dtype": str(data.dtype),
        "sha256": hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest(),
    }


def scientific_fingerprint(fig: plt.Figure) -> str:
    payload: list[dict[str, Any]] = []
    for ax in fig.axes:
        record: dict[str, Any] = {
            "xlim": list(map(float, ax.get_xlim())),
            "ylim": list(map(float, ax.get_ylim())),
            "xscale": ax.get_xscale(),
            "yscale": ax.get_yscale(),
            "lines": [],
            "collections": [],
            "patches": [],
            "images": [],
        }
        for line in ax.lines:
            record["lines"].append({"x": _array_payload(line.get_xdata()), "y": _array_payload(line.get_ydata())})
        for collection in ax.collections:
            item: dict[str, Any] = {}
            offsets = collection.get_offsets()
            if offsets is not None:
                item["offsets"] = _array_payload(offsets)
            values = collection.get_array()
            if values is not None:
                item["array"] = _array_payload(values)
            record["collections"].append(item)
        for patch in ax.patches:
            item = {"type": type(patch).__name__}
            for attribute in ("get_x", "get_y", "get_width", "get_height"):
                if hasattr(patch, attribute):
                    item[attribute[4:]] = float(getattr(patch, attribute)())
            record["patches"].append(item)
        for image in ax.images:
            record["images"].append(_array_payload(image.get_array()))
        payload.append(record)
    encoded = json.dumps(payload, sort_keys=True, allow_nan=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def visible_colors(fig: plt.Figure) -> set[str]:
    colors: set[str] = set()
    for ax in fig.axes:
        for line in ax.lines:
            try:
                colors.add(to_hex(line.get_color()).upper())
            except ValueError:
                pass
        for patch in ax.patches:
            for rgba in (patch.get_facecolor(), patch.get_edgecolor()):
                if len(rgba) == 4 and rgba[3] > 0:
                    colors.add(to_hex(rgba).upper())
        for collection in ax.collections:
            for rgba_values in (collection.get_facecolors(), collection.get_edgecolors()):
                for rgba in rgba_values:
                    if len(rgba) == 4 and rgba[3] > 0:
                        colors.add(to_hex(rgba).upper())
    return colors


def remove_main_title(fig: plt.Figure) -> None:
    title = getattr(fig, "_suptitle", None)
    if title is not None:
        title.remove()
        fig._suptitle = None


def replace_text(fig: plt.Figure, replacements: dict[str, str]) -> None:
    for ax in fig.axes:
        for location in ("left", "center", "right"):
            current = ax.get_title(loc=location)
            if current in replacements:
                ax.set_title(replacements[current], loc=location)
        for text in ax.texts:
            if text.get_text() in replacements:
                text.set_text(replacements[text.get_text()])


def common_typography(fig: plt.Figure) -> None:
    for ax in fig.axes:
        for title in (ax._left_title, ax.title, ax._right_title):
            title.set_fontsize(12.0)
        ax.xaxis.label.set_fontsize(13.0)
        ax.yaxis.label.set_fontsize(13.0)
        ax.tick_params(axis="both", which="both", labelsize=11.0)
        for text in ax.texts:
            if text.get_text().strip().lower() in {"a", "b", "c", "d", "e", "f"} and text.get_weight() == "bold":
                text.set_fontsize(12.0)
            else:
                text.set_fontsize(11.0)
        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontsize(12.0)
            title = legend.get_title()
            if title is not None:
                title.set_fontsize(12.0)
    for legend in fig.legends:
        for text in legend.get_texts():
            text.set_fontsize(12.0)
        if legend.get_title() is not None:
            legend.get_title().set_fontsize(12.0)


def shared_legend(fig: plt.Figure, source_ax: plt.Axes, *, ncol: int, y: float = 0.01) -> None:
    handles, labels = source_ax.get_legend_handles_labels()
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
    for legend in list(fig.legends):
        legend.remove()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=True)


def adapt_layout(asset_id: str, fig: plt.Figure) -> None:
    remove_main_title(fig)
    replacements: dict[str, str] = {}
    if asset_id == "GEN-01":
        replacements = {
            "P1: fixed-point physics-only PINN": "P1: fixed-point physics-only",
            "P2: fixed-$M$ physics-only and hybrid branches": "P2: physics-only and hybrid",
            "P3: C50/N720 atlas with 50 experts": "P3: 50-expert atlas",
            "Interior and boundary\ncollocation": "Collocation\n(interior/boundary)",
            "Riccati PINN\ntwo modal experts": "Riccati PINN\n2 modal experts",
            "Riccati PINN\nexperts $\\alpha\\leq0.4$ / $>0.4$": "Riccati PINN\n2 $\\alpha$ experts",
            "Assignment to\noverlapping charts": "Overlapping-chart\nassignment",
            "50 experts\n3 modal families": "50 experts\n3 families",
            "Sealed TEST 2000\nnever used for training": "Sealed TEST 2,000\ntraining-excluded",
        }
    elif asset_id == "P1-01":
        replacements = {
            "Eigenvalue prediction at $M=0.5$, $\\alpha=0.5$": "Fixed-point eigenvalue",
            "Trajectory minimum versus selected checkpoint": "Checkpoint selection",
        }
        for ax in fig.axes:
            legend = ax.get_legend()
            if legend is not None:
                for text in legend.get_texts():
                    text.set_text(text.get_text().replace("Selected checkpoint (independent audit)", "Selected checkpoint").replace("Closest recorded trajectory error", "Trajectory minimum").replace("Selected-checkpoint error", "Selected checkpoint"))
        left_legend = fig.axes[0].get_legend()
        if left_legend is not None:
            for text in left_legend.get_texts():
                if text.get_text().startswith("Classical reference:"):
                    text.set_text("Classical reference")
            left_legend.set_loc("upper right")
    elif asset_id == "P2-01":
        shared_legend(fig, fig.axes[0], ncol=4, y=0.012)
    elif asset_id == "P3-04":
        replacements = {"Checkpoint-selection distribution": "Selected-checkpoint epochs"}
        shared_legend(fig, fig.axes[0], ncol=3)
    elif asset_id == "P3-01":
        replacements = {
            "50 charts and 720 anchors": "Charts and anchors",
            "Median $|\\Delta c_i|$ per bin": "Median spectral error",
            "Median modal error $e_p$ per bin": "Median modal error",
        }
        if len(fig.axes) >= 5:
            fig.axes[3].set_ylabel("")
            fig.axes[4].set_ylabel("")
            fig.axes[3].set_title("$|\\Delta c_i|$", fontsize=11.0, pad=4)
            fig.axes[4].set_title("$e_p$", fontsize=11.0, pad=4)
        atlas_handles, atlas_labels = fig.axes[0].get_legend_handles_labels()
        failure_handles, failure_labels = fig.axes[1].get_legend_handles_labels()
        for ax in fig.axes[:3]:
            legend = ax.get_legend()
            if legend is not None:
                legend.remove()
        fig.legend(
            atlas_handles + failure_handles,
            atlas_labels + failure_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.005),
            ncol=3,
            frameon=True,
        )
    elif asset_id == "P3-02":
        shared_legend(fig, fig.axes[1], ncol=4, y=0.995)
    elif asset_id == "P4-01":
        replacements = {
            "Joint spectral + modal success": "Joint success",
            "Spectral error distribution": "Spectral-error CDF",
            "Budget and seed variability": "Budget/seed",
        }
        fig.axes[0].set_xticklabels(["Direct PINN", "PINN-seeded", "Random"], rotation=20, ha="right")
        for text in fig.axes[0].texts:
            if "/" in text.get_text() and "%" in text.get_text():
                # Counts remain in the reproducibility table and in the revised
                # P4 candidate; hiding them here prevents collisions at the
                # provisional two-column article size.
                text.set_visible(False)
        shared_legend(fig, fig.axes[1], ncol=3)
    elif asset_id == "P4-04":
        replacements = {"Original and rescored joint successes by method": "Original and rescored joint successes"}
    replace_text(fig, replacements)
    common_typography(fig)
    # Keep panel labels distinct from centered panel descriptors.
    for ax in fig.axes:
        for text in ax.texts:
            if text.get_text().strip().lower() in {"a", "b", "c", "d", "e", "f"} and text.get_weight() == "bold":
                text.set_position((-0.13, 1.03))

    if asset_id == "GEN-01":
        fig.set_layout_engine(None)
        positions = [
            (0.04, 0.685, 0.92, 0.285),
            (0.04, 0.355, 0.92, 0.285),
            (0.04, 0.025, 0.92, 0.285),
        ]
        for ax, position in zip(fig.axes, positions):
            ax.set_position(position)
            title = ax.get_title(loc="left")
            ax.set_title(title, loc="left", x=0.06, pad=5)
            for text in ax.texts:
                if text.get_text().strip().lower() in {"a", "b", "c"} and text.get_weight() == "bold":
                    text.set_position((0.0, 1.02))
    elif asset_id == "P2-01":
        fig.set_layout_engine(None)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.93, bottom=0.32, wspace=0.10)
    elif asset_id == "P3-04":
        fig.set_layout_engine(None)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.93, bottom=0.25, wspace=0.22)
    elif asset_id == "P3-01":
        fig.set_layout_engine(None)
        data_axes = fig.axes[:3]
        color_axes = fig.axes[3:]
        for ax, position in zip(data_axes, [
            (0.07, 0.31, 0.22, 0.58),
            (0.37, 0.31, 0.21, 0.58),
            (0.70, 0.31, 0.21, 0.58),
        ]):
            ax.set_position(position)
        for ax, position in zip(color_axes, [
            (0.595, 0.35, 0.018, 0.46),
            (0.925, 0.35, 0.018, 0.46),
        ]):
            ax.set_position(position)
        for ax in data_axes:
            ax.set_title(ax.get_title(), fontsize=11.0, pad=8)
            for text in ax.texts:
                if text.get_text().strip().lower() in {"a", "b", "c"} and text.get_weight() == "bold":
                    text.set_position((-0.08, 1.04))
    elif asset_id == "P3-02":
        fig.set_layout_engine(None)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.08, hspace=0.18, wspace=0.24)
    elif asset_id == "P4-01":
        fig.set_layout_engine(None)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.28, wspace=0.45)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", choices=sorted(PROFILES), default="two-column")
    parser.add_argument("--with-title", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dpi", type=int, default=360)
    args = parser.parse_args()
    if args.dpi < 300:
        raise SystemExit("Article PNG exports require at least 300 dpi")
    if args.layout == "one-column":
        raise SystemExit("The ten selected multi-panel figures are not approved for the provisional one-column profile")

    ARTICLE.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    source_before = canonical_hashes()

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    core = importlib.import_module("generate_core_assets")
    final = importlib.import_module("generate_final_scientific_assets")
    core.configure_style()
    final.configure_style()
    core.INTERMEDIATE = INTERMEDIATE
    core.TABLE_CSV = INTERMEDIATE
    final.INTERMEDIATE = INTERMEDIATE
    final.TABLE_CSV = INTERMEDIATE

    outputs: list[Path] = []
    audit_rows: list[dict[str, Any]] = []
    active_asset: dict[str, str | None] = {"id": None}

    def article_exporter(fig: plt.Figure, _: Path, *, pdf: bool = True, dpi: int | None = None) -> list[Path]:
        asset_id = active_asset["id"]
        if asset_id is None:
            raise RuntimeError("No active asset id")
        spec = FIGURES[asset_id]
        before = scientific_fingerprint(fig)
        fig.set_size_inches(PROFILES[args.layout]["width_in"], spec["height_in"], forward=True)
        if not args.with_title:
            adapt_layout(asset_id, fig)
        else:
            common_typography(fig)
        after = scientific_fingerprint(fig)
        if before != after:
            raise RuntimeError(f"Scientific artist fingerprint changed for {asset_id}")
        colors = visible_colors(fig)
        missing_colors = sorted(color for color in EXPECTED_COLORS[asset_id] if color.upper() not in colors)
        if missing_colors:
            raise RuntimeError(f"Expected colors missing from {asset_id}: {missing_colors}; present={sorted(colors)}")

        output_stem = ARTICLE / f"{spec['stem']}_article"
        created = [output_stem.with_suffix(".pdf"), output_stem.with_suffix(".svg"), output_stem.with_suffix(".png")]
        fig.savefig(created[0], bbox_inches="tight", pad_inches=0.04)
        fig.savefig(created[1], bbox_inches="tight", pad_inches=0.04)
        fig.savefig(created[2], dpi=args.dpi, bbox_inches="tight", pad_inches=0.04)
        for path in created:
            outputs.append(path)
        audit_rows.append({
            "asset_id": asset_id,
            "article_stem": output_stem.relative_to(ROOT).as_posix(),
            "layout_profile": args.layout,
            "with_title": args.with_title,
            "nominal_width_in": PROFILES[args.layout]["width_in"],
            "nominal_height_in": spec["height_in"],
            "png_dpi": args.dpi,
            "scientific_fingerprint_before": before,
            "scientific_fingerprint_after": after,
            "fingerprint_status": "PASS",
            "color_status": "PASS",
            "journal_status": "JOURNAL_TEMPLATE_PENDING",
            "author_approval": "PENDING",
        })
        plt.close(fig)
        return created

    core.export_figure = article_exporter
    final.export_figure = article_exporter
    for asset_id, spec in FIGURES.items():
        active_asset["id"] = asset_id
        module = core if spec["builder_module"] == "core" else final
        builder: Callable[[], list[Path]] = getattr(module, spec["builder"])
        builder()
        print(f"{asset_id} {spec['stem']}", flush=True)
    active_asset["id"] = None

    source_after = canonical_hashes()
    if source_before != source_after:
        raise RuntimeError("A canonical source figure changed during article export")
    write_csv(AUDIT / "SOURCE_CANONICAL_SHA256.csv", source_after)
    write_csv(AUDIT / "ARTICLE_FIGURE_GENERATION_AUDIT.csv", audit_rows)
    corrected_stems = {f"{spec['stem']}_article" for spec in APPROVED_CORRECTED_FIGURES.values()}
    manifest = []
    for path in sorted(ARTICLE.iterdir()):
        if path.suffix not in {".pdf", ".svg", ".png"}:
            continue
        generator = (
            "scripts/generate_figures/generate_corrected_p0_p4_figures.py"
            if path.stem in corrected_stems
            else "scripts/generate_figures/generate_article_figures.py"
        )
        manifest.append({
            "relative_path": path.relative_to(ROOT).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
            "generator": generator,
        })
    write_csv(AUDIT / "ARTICLE_FIGURE_MANIFEST.csv", manifest)
    parameters = {
        "status": "JOURNAL_TEMPLATE_PENDING",
        "selected_profile": args.layout,
        "profiles": PROFILES,
        "with_title": args.with_title,
        "png_dpi": args.dpi,
        "font_targets_pt": {"legend": 12.0, "axis_labels": 13.0, "ticks": 11.0, "annotations": 11.0, "panel_titles": 12.0},
        "scientific_colors": {"classical": CLASSICAL, "pinn": PINN, "pinn_seeded_shooting": SEEDED, "random_shooting": RANDOM},
        "figures": FIGURES | APPROVED_CORRECTED_FIGURES,
    }
    (ARTICLE / "EXPORT_PARAMETERS.json").write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "base_article_figures": len(FIGURES), "approved_corrected_figures_preserved": len(APPROVED_CORRECTED_FIGURES), "outputs": len(outputs)}, indent=2))


if __name__ == "__main__":
    main()
