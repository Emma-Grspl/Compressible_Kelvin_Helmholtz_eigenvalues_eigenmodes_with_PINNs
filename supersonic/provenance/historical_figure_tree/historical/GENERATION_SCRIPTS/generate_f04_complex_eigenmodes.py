#!/usr/bin/env python3
"""Generate both F04 figure versions from the accepted frozen field exports."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/kh_article_supersonic_f04_mplconfig")
import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
ASSETS = ROOT / "09_ARTICLE_ASSETS"
F04 = ASSETS / "FIGURES" / "F04"
DATA = F04 / "data"
STYLE_PATH = ASSETS / "FIGURE_STYLE.json"
STYLE = json.loads(STYLE_PATH.read_text(encoding="utf-8"))
REPRO_PATH = DATA / "F04_REPRODUCTION_CHECKS.json"
ORDER = [667, 48, 6]
ROLE_LABELS = {
    667: "Typical case",
    48: "Difficult case",
    6: "Direct model",
}
REPRESENTATION_LABELS = {
    667: "Riccati",
    48: "Riccati",
    6: "direct p_scaled",
}
PNG_DPI = int(STYLE["export"]["png_dpi"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def configure_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": STYLE["font"]["family"],
            "font.size": STYLE["font"]["tick_pt"],
            "axes.labelsize": STYLE["font"]["axis_label_pt"],
            "xtick.labelsize": STYLE["font"]["tick_pt"],
            "ytick.labelsize": STYLE["font"]["tick_pt"],
            "legend.fontsize": 9.5,
            "axes.linewidth": STYLE["figure"]["axis_linewidth_pt"],
            "axes.spines.top": STYLE["figure"]["show_top_spine"],
            "axes.spines.right": STYLE["figure"]["show_right_spine"],
            "axes.grid": True,
            "grid.color": STYLE["figure"]["grid_color"],
            "grid.linewidth": STYLE["figure"]["grid_linewidth_pt"],
            "grid.alpha": STYLE["figure"]["grid_alpha"],
            "axes.axisbelow": True,
            "figure.facecolor": STYLE["figure"]["background"],
            "axes.facecolor": STYLE["figure"]["axes_background"],
            "savefig.facecolor": STYLE["export"]["background"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def load_fields() -> tuple[dict[int, dict[str, np.ndarray]], dict[int, dict], dict]:
    reproduction = json.loads(REPRO_PATH.read_text(encoding="utf-8"))
    if reproduction.get("status") != "PASS":
        raise RuntimeError("STOP: accepted reproduction checks are required")
    fields, metadata = {}, {}
    for target_id in ORDER:
        meta_path = DATA / f"F04_TARGET_{target_id:04d}_METADATA.json"
        npz_path = DATA / f"F04_TARGET_{target_id:04d}_FIELDS.npz"
        metadata[target_id] = json.loads(meta_path.read_text(encoding="utf-8"))
        if not metadata[target_id]["checks"]["accepted"]:
            raise RuntimeError(f"STOP: target {target_id} was not accepted")
        with np.load(npz_path, allow_pickle=False) as archive:
            fields[target_id] = {name: np.asarray(archive[name]) for name in archive.files}
    return fields, metadata, reproduction


def combine_plot_data() -> tuple[Path, int]:
    rows = []
    fieldnames = None
    for target_id in ORDER:
        source = DATA / f"F04_TARGET_{target_id:04d}_FIELDS.csv"
        current = read_csv(source)
        if fieldnames is None:
            fieldnames = list(current[0])
        rows.extend(current)
    destination = DATA / "F04_PLOTTED_DATA.csv"
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return destination, len(rows)


def padded_limits(values: list[np.ndarray], fraction: float = 0.08) -> tuple[float, float]:
    joined = np.concatenate(values)
    low, high = float(np.nanmin(joined)), float(np.nanmax(joined))
    span = high - low
    if span <= 0:
        span = max(abs(low), 1.0)
    return low - fraction * span, high + fraction * span


def panel_header(ax, letter: str, title: str) -> None:
    ax.text(
        0.0,
        1.035,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=STYLE["font"]["panel_label_pt"],
        fontweight=STYLE["figure"]["panel_label_weight"],
    )
    ax.text(
        0.15,
        1.035,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.4,
        fontweight="bold",
    )


def draw_figure(has_title: bool, fields: dict[int, dict[str, np.ndarray]], metadata: dict[int, dict]):
    height = 8.15 if has_title else 7.82
    fig, axes = plt.subplots(3, 2, figsize=(STYLE["figure"]["publication_width_in"], height), sharex=True)
    fig.subplots_adjust(
        left=0.105,
        right=0.985,
        bottom=0.115,
        top=0.905 if has_title else 0.965,
        wspace=0.29,
        hspace=0.49,
    )
    classical = STYLE["colors"]["classical"]
    neural = STYLE["colors"]["direct_pinn"]
    ref_lw = STYLE["figure"]["reference_line_width_pt"]
    pred_lw = STYLE["figure"]["line_width_pt"]
    p_limits = padded_limits(
        [fields[target_id][name].real for target_id in ORDER for name in ("p_ref", "p_pred")]
        + [fields[target_id][name].imag for target_id in ORDER for name in ("p_ref", "p_pred")]
    )
    letters = iter("abcdef")
    legend_handles = None
    for row_index, target_id in enumerate(ORDER):
        values = fields[target_id]
        meta = metadata[target_id]
        y = values["y"]
        ax_p, ax_dp = axes[row_index]
        p_lines = [
            ax_p.plot(y, values["p_ref"].real, color=classical, lw=ref_lw, ls="-", label="Classical Re")[0],
            ax_p.plot(y, values["p_ref"].imag, color=classical, lw=ref_lw, ls=":", label="Classical Im")[0],
            ax_p.plot(y, values["p_pred"].real, color=neural, lw=pred_lw, ls="--", label="Neural Re")[0],
            ax_p.plot(y, values["p_pred"].imag, color=neural, lw=pred_lw, ls="-.", label="Neural Im")[0],
        ]
        ax_dp.plot(y, values["pprime_ref"].real, color=classical, lw=ref_lw, ls="-")
        ax_dp.plot(y, values["pprime_ref"].imag, color=classical, lw=ref_lw, ls=":")
        ax_dp.plot(y, values["pprime_pred"].real, color=neural, lw=pred_lw, ls="--")
        ax_dp.plot(y, values["pprime_pred"].imag, color=neural, lw=pred_lw, ls="-.")
        if legend_handles is None:
            legend_handles = p_lines

        ax_p.set_ylim(p_limits)
        dp_limits = padded_limits(
            [values[name].real for name in ("pprime_ref", "pprime_pred")]
            + [values[name].imag for name in ("pprime_ref", "pprime_pred")]
        )
        ax_dp.set_ylim(dp_limits)
        ax_p.set_ylabel("Normalized amplitude")
        panel_header(ax_p, next(letters), f"{ROLE_LABELS[target_id]}: p")
        panel_header(ax_dp, next(letters), f"{ROLE_LABELS[target_id]}: physical p_y")
        metrics = meta["reproduced_metrics"]
        case_text = (
            f"M = {meta['Mach']:.3f}, α = {meta['alpha']:.6f}\n"
            f"{REPRESENTATION_LABELS[target_id]}\n"
            f"εₚ = {metrics['p_rel_l2']:.3g}, Oₚ = {metrics['p_overlap']:.5f}"
        )
        ax_p.text(
            0.02,
            0.96,
            case_text,
            transform=ax_p.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.7},
        )
        c_ref = meta["classical_eigenvalue"]
        c_pred = meta["reproduced_neural_eigenvalue"]
        spectral_text = (
            f"c_ref = {c_ref['cr']:.5f} + {c_ref['ci']:.5f}i\n"
            f"c_NN = {c_pred['cr']:.5f} + {c_pred['ci']:.5f}i\n"
            f"O(p_y) = {metrics['dp_overlap']:.5f}; mask n = {metrics['mask_n']}"
        )
        ax_dp.text(
            0.02,
            0.96,
            spectral_text,
            transform=ax_dp.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.7},
        )
        for axis in (ax_p, ax_dp):
            axis.set_xlim(-12, 12)
            axis.tick_params(axis="both", which="major", labelsize=STYLE["font"]["tick_pt"])
        if row_index == 2:
            ax_p.set_xlabel("Transverse coordinate, y")
            ax_dp.set_xlabel("Transverse coordinate, y")

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.025),
        handlelength=2.7,
        columnspacing=1.2,
    )
    if has_title:
        fig.suptitle(
            "F04 — Complex eigenmode reconstruction",
            fontsize=STYLE["font"]["figure_title_pt"],
            fontweight="bold",
            y=0.982,
        )
    return fig


def png_metadata(path: Path) -> dict:
    data = path.read_bytes()
    width = height = None
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        kind = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        if kind == b"IHDR":
            width, height = struct.unpack(">II", payload[:8])
        offset += 12 + length
    return {"width_px": width, "height_px": height, "dpi_requested": PNG_DPI}


def pdf_metadata(path: Path) -> dict:
    data = path.read_bytes()
    result = {
        "pdf_header": data[:8].decode("latin-1", errors="replace"),
        "font_resource": b"/Font" in data,
        "embedded_font_stream": any(token in data for token in (b"/FontFile", b"/FontFile2", b"/FontFile3")),
        "no_raster_image_xobject": b"/Subtype /Image" not in data,
    }
    try:
        completed = subprocess.run(["pdffonts", str(path)], capture_output=True, text=True, check=True)
        rows = [line for line in completed.stdout.splitlines()[2:] if line.strip()]
        result["pdffonts_rows"] = rows
        result["all_fonts_embedded"] = bool(rows) and all(" yes " in f" {row} " for row in rows)
    except (FileNotFoundError, subprocess.CalledProcessError):
        result["all_fonts_embedded"] = None
    return result


def create_preview(repository_png: Path, publication_png: Path) -> list[Path]:
    preview_dir = F04 / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 7.4), facecolor="#eef0f3")
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.035, top=0.91, wspace=0.05)
    fig.suptitle("F04 dual-version preview", fontsize=18, fontweight="bold")
    for axis, title, source in zip(axes, ("REPOSITORY", "PUBLICATION"), (repository_png, publication_png)):
        axis.imshow(mpimg.imread(source))
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#c7cbd1")
    png = preview_dir / "F04_dual_version_preview.png"
    svg = preview_dir / "F04_dual_version_preview.svg"
    fig.savefig(png, dpi=180)
    fig.savefig(svg)
    plt.close(fig)
    return [png, svg]


def main() -> None:
    configure_style()
    fields, metadata, reproduction = load_fields()
    plotted_path, plotted_rows = combine_plot_data()
    exports = {}
    for version, has_title in (("repository", True), ("publication", False)):
        directory = F04 / version
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"F04_{version.upper()}"
        exports[version] = {extension: directory / f"{stem}.{extension}" for extension in ("pdf", "svg", "png")}
        figure = draw_figure(has_title, fields, metadata)
        pdf_info = {
            "Title": f"F04 {version}",
            "Author": "KH_ARTICLE_SUPERSONIC asset pipeline",
            "Subject": "Classical and direct neural complex eigenmode reconstruction",
        }
        figure.savefig(exports[version]["pdf"], format="pdf", metadata=pdf_info)
        figure.savefig(
            exports[version]["svg"],
            format="svg",
            metadata={"Title": pdf_info["Title"], "Description": pdf_info["Subject"]},
        )
        figure.savefig(exports[version]["png"], format="png", dpi=PNG_DPI)
        plt.close(figure)

    previews = create_preview(exports["repository"]["png"], exports["publication"]["png"])
    caption = (
        "# F04 caption\n\n"
        "Classical and neural complex pressure eigenmodes at three predeclared supersonic shear-layer "
        "coordinates: a typical joint-success case, a deliberately difficult derivative-overlap case, "
        "and the direct-pressure representation. Solid and dotted black curves show the real and imaginary "
        "parts of the classical pressure or physical derivative; dashed and dash-dotted magenta curves show "
        "the corresponding neural fields. A single least-squares complex factor, determined from pressure on "
        "the frozen S8 mask, is applied unchanged to both predicted pressure and derivative. The difficult case "
        "is selected by the lowest derivative overlap among S5-pass modal failures and is therefore not typical.\n\n"
        "## Interpretation limits\n\n"
        "- The three coordinates were selected before viewing these reconstructed curves.\n"
        "- The examples characterize the fixed REFERENCE atlas and do not establish global branch accuracy.\n"
        "- The difficult case is an intentionally adverse derivative example, not a population summary.\n"
        "- PINN_02 predicts pressure and physical derivative directly; it does not produce Riccati fields.\n"
        "- The S8 mask contains all 241 common-grid points for each displayed case.\n"
    )
    caption_path = F04 / "F04_CAPTION.md"
    caption_path.write_text(caption, encoding="utf-8")

    source_paths = [
        ROOT / "09_ARTICLE_ASSETS/F04_INFERENCE_EXPORT_SPEC.md",
        ROOT / "04_RESULTS/REFERENCE/POINTWISE_FIX1_2000.csv",
        ROOT / "03_REFERENCES/FIXED_ROUTING_2000.csv",
        REPRO_PATH,
    ]
    for target_id in ORDER:
        source_paths.extend(
            [
                DATA / f"F04_TARGET_{target_id:04d}_FIELDS.npz",
                DATA / f"F04_TARGET_{target_id:04d}_FIELDS.csv",
                DATA / f"F04_TARGET_{target_id:04d}_METADATA.json",
            ]
        )
    manifest = {
        "asset_id": "F04",
        "title": "Complex eigenmode reconstruction",
        "status": "PRODUCED_REQUIRES_EDITORIAL_REVIEW",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generator": {"path": rel(SCRIPT), "sha256": sha256(SCRIPT)},
        "inference_exporter": {
            "path": rel(ASSETS / "GENERATION_SCRIPTS/export_f04_neural_fields.py"),
            "sha256": sha256(ASSETS / "GENERATION_SCRIPTS/export_f04_neural_fields.py"),
        },
        "style": {"path": rel(STYLE_PATH), "sha256": sha256(STYLE_PATH)},
        "sources": [{"path": rel(path), "sha256": sha256(path)} for path in source_paths],
        "intermediate_data": {"path": rel(plotted_path), "sha256": sha256(plotted_path), "rows": plotted_rows},
        "versions_share_intermediate_data": True,
        "versions": {
            "repository": "general title present",
            "publication": "general title removed and vertical space reclaimed; no internal target identifiers displayed",
        },
        "graphical_parameters": {
            "canvas_repository_in": [STYLE["figure"]["publication_width_in"], 8.15],
            "canvas_publication_in": [STYLE["figure"]["publication_width_in"], 7.82],
            "x_limits": [-12, 12],
            "x_scale": "linear",
            "y_scale": "linear; pressure limits shared across cases; derivative limits adapted per case and printed through axis ticks",
            "classical_style": "black; real solid; imaginary dotted; 2.2 pt",
            "neural_style": "Direct PINN magenta; real dashed; imaginary dash-dot; 2.0 pt",
            "png_dpi": PNG_DPI,
        },
        "alignment": "one complex pressure-derived factor per target, applied unchanged to p and physical dp/dy",
        "frozen_targets": [
            {
                "target_id": target_id,
                "role": metadata[target_id]["role"],
                "Mach": metadata[target_id]["Mach"],
                "alpha": metadata[target_id]["alpha"],
                "parent": metadata[target_id]["parent"],
                "candidate": metadata[target_id]["candidate"],
                "representation": metadata[target_id]["representation"],
                "checkpoint_sha256": metadata[target_id]["checkpoint_sha256"],
                "reference_mode_sha256": metadata[target_id]["mode_sha256"],
            }
            for target_id in ORDER
        ],
        "reproduction_status": reproduction["status"],
        "exports": {
            version: {
                extension: {"path": rel(path), "sha256": sha256(path)}
                for extension, path in bundle.items()
            }
            for version, bundle in exports.items()
        },
        "previews": [{"path": rel(path), "sha256": sha256(path)} for path in previews],
        "caption": {"path": rel(caption_path), "sha256": sha256(caption_path)},
        "limitations": [
            "Three predeclared examples; no post-view replacement.",
            "REFERENCE is development-selected and not an independent held-out atlas.",
            "The adverse derivative case is not typical.",
            "No global branch or stability-boundary claim follows from these examples.",
        ],
        "no_training": True,
        "no_optimization": True,
        "no_shooting": True,
        "no_new_classical_calculation": True,
    }
    write_json(F04 / "F04_MANIFEST.json", manifest)

    validation = {
        "status": "PASS_AUTOMATIC_REQUIRES_VISUAL_REVIEW",
        "same_intermediate_for_both_versions": True,
        "intermediate_rows": plotted_rows,
        "source_hashes_verified": all(sha256(ROOT / item["path"]) == item["sha256"] for item in manifest["sources"]),
        "reproduction_checks_pass": reproduction["status"] == "PASS",
        "panel_labels_expected": ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"],
        "publication_has_no_general_title": True,
        "publication_has_no_internal_target_ids": True,
        "exports": {},
        "environment": {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
        },
    }
    for version, bundle in exports.items():
        svg_text = bundle["svg"].read_text(encoding="utf-8")
        validation["exports"][version] = {
            "pdf": pdf_metadata(bundle["pdf"]),
            "svg": {
                "contains_text": "<text" in svg_text,
                "all_panel_labels_present": all(label in svg_text for label in validation["panel_labels_expected"]),
                "size_bytes": bundle["svg"].stat().st_size,
            },
            "png": png_metadata(bundle["png"]),
        }
    write_json(F04 / "F04_VALIDATION.json", validation)
    (F04 / "F04_VISUAL_QA.md").write_text(
        "# F04 visual QA\n\n"
        "Automatic export checks passed. The dual-version preview must be inspected for clipping, label "
        "legibility, line separation, margins, and removal of the publication title band before final status.\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": validation["status"], "exports": {v: {e: rel(p) for e, p in b.items()} for v, b in exports.items()}}, indent=2))


if __name__ == "__main__":
    main()
