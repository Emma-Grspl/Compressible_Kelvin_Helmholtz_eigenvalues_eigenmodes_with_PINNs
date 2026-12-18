from pathlib import Path
import hashlib
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path.cwd()
OUT = ROOT / "09_ARTICLE_ASSETS/FIGURES/F08"

for folder in ("repository", "publication", "data"):
    (OUT / folder).mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

# Consistent colors for training stages.
COLORS = {
    "spectral": "#477EAF",
    "modal": "#27857E",
    "joint": "#8266A8",
}

FILLS = {
    "spectral": "#EDF3F9",
    "modal": "#EAF5F2",
    "joint": "#F2EEF7",
}

TEXT = "#20252B"

# Scientific content shared by both figure versions.
PIPELINES = {
    "Subsonic": [
        {
            "kind": "modal",
            "title": "Modal training",
            "line1": r"Fixed interpolated $c_i$",
            "line2": "Physics + modal data",
        },
        {
            "kind": "spectral",
            "title": "Spectral prefit",
            "line1": "Modal network frozen",
            "line2": "Classical spectral data",
        },
        {
            "kind": "joint",
            "title": "Joint training",
            "line1": "Both networks trainable",
            "line2": "Physics + classical data",
        },
    ],
    "Supersonic": [
        {
            "kind": "spectral",
            "title": "Spectral prefit",
            "line1": "Modal network frozen",
            "line2": r"Spectral data: $c_r,c_i$",
        },
        {
            "kind": "modal",
            "title": "Modal training",
            "line1": "Spectral network frozen",
            "line2": "Physics + modal data",
        },
        {
            "kind": "joint",
            "title": "Joint training",
            "line1": "Both networks trainable",
            "line2": "Physics + classical data",
        },
    ],
}

DATA = OUT / "data/F08_PIPELINES.json"

DATA.write_text(
    json.dumps(PIPELINES, indent=2) + "\n",
    encoding="utf-8",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_stage(ax, x, y, stage, width=1.78, height=0.94):

    kind = stage["kind"]

    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.015,rounding_size=0.055",
        facecolor=FILLS[kind],
        edgecolor=COLORS[kind],
        linewidth=1.15,
    )
    ax.add_patch(box)

    ax.text(
        x + width / 2,
        y + 0.72,
        stage["title"],
        ha="center",
        va="center",
        fontsize=10.4,
        fontweight="bold",
        color=COLORS[kind],
    )

    ax.text(
        x + width / 2,
        y + 0.43,
        stage["line1"],
        ha="center",
        va="center",
        fontsize=8.5,
        color=TEXT,
    )

    ax.text(
        x + width / 2,
        y + 0.20,
        stage["line2"],
        ha="center",
        va="center",
        fontsize=8.5,
        color=TEXT,
    )


def draw_arrow(ax, x0, x1, y):

    ax.add_patch(
        FancyArrowPatch(
            (x0, y),
            (x1, y),
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.1,
            color="#626970",
            shrinkA=0,
            shrinkB=0,
        )
    )


def generate(version):

    repository = version == "repository"

    width = 7.2
    height = 3.30 if repository else 2.90

    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])

    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    xs = [1.15, 3.17, 5.19]
    box_width = 1.78

    rows = {
        "Subsonic": 1.48,
        "Supersonic": 0.22,
    }

    if repository:
        ax.text(
            width / 2,
            height - 0.19,
            "Comparison of subsonic and supersonic training strategies",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color=TEXT,
        )

    # Shared column labels.
    for i, x in enumerate(xs, start=1):

        ax.text(
            x + box_width / 2,
            2.66,
            f"Stage {i}",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=TEXT,
        )

    # Training pipelines.
    for regime, stages in PIPELINES.items():

        y = rows[regime]

        ax.text(
            0.55,
            y + 0.47,
            regime,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=TEXT,
        )

        for i, stage in enumerate(stages):

            draw_stage(ax, xs[i], y, stage)

            if i < 2:
                draw_arrow(
                    ax,
                    xs[i] + box_width + 0.035,
                    xs[i + 1] - 0.035,
                    y + 0.47,
                )

    # Discrete separation between regimes.
    ax.plot(
        [0.12, 7.02],
        [1.32, 1.32],
        color="#D9DDE1",
        linewidth=0.7,
    )

    stem = (
        "F08_training_pipeline_comparison_"
        + version.upper()
    )

    exports = {}

    for ext in ("pdf", "svg", "png"):

        path = OUT / version / f"{stem}.{ext}"

        fig.savefig(
            path,
            dpi=320,
            facecolor="white",
        )

        exports[ext] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path),
        }

        print("CREATED:", path.relative_to(ROOT))

    plt.close(fig)

    return exports


exports = {
    version: generate(version)
    for version in ("repository", "publication")
}

caption = (
    "Comparison of the training strategies used in the "
    "subsonic and supersonic atlases. In the subsonic regime, "
    "modal training uses fixed eigenvalues interpolated from "
    "classical anchors before spectral pretraining. In the "
    "supersonic regime, spectral pretraining precedes modal "
    "optimization. Both procedures conclude with joint "
    "spectral and modal training."
)

caption_path = OUT / "F08_CAPTION.md"

caption_path.write_text(
    "# F08 caption\n\n" + caption + "\n",
    encoding="utf-8",
)

audit = (
    ROOT
    / "DOCUMENTATION/MANUSCRIPT_AUDITS"
    / "SECTION_04_NEURAL_METHODOLOGY_AUDIT.md"
)

sources = {
    "subsonic": "Subsonic training protocol described in the manuscript.",
    "supersonic": {
        "path": str(audit.relative_to(ROOT)),
        "sha256": sha256(audit) if audit.is_file() else None,
        "section": "A7. Training and optimization",
    },
}

manifest = {
    "asset_id": "F08",
    "title": "Comparison of training strategies",
    "status": "PRODUCED_REQUIRES_EDITORIAL_REVIEW",
    "sources": sources,
    "generator": {
        "path": str(Path(__file__).resolve().relative_to(ROOT)),
        "sha256": sha256(Path(__file__).resolve()),
    },
    "data": {
        "path": str(DATA.relative_to(ROOT)),
        "sha256": sha256(DATA),
    },
    "caption": {
        "path": str(caption_path.relative_to(ROOT)),
        "sha256": sha256(caption_path),
    },
    "exports": exports,
    "png_dpi": 320,
    "scientific_recomputation": False,
    "historical_results_modified": False,
    "same_data_for_both_versions": True,
    "interpretation_limits": [
        "The figure documents the implemented training order.",
        "It does not establish that either order is optimal.",
    ],
}

(OUT / "F08_MANIFEST.json").write_text(
    json.dumps(manifest, indent=2) + "\n",
    encoding="utf-8",
)

print("\nF08_GENERATION_COMPLETE")
print("Output:", OUT)

