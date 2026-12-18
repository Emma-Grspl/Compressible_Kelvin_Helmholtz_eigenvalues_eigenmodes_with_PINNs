"""Central plotting contract for all active ARTICLE_KH publication generators."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib as mpl


FONT_FAMILY = "DejaVu Sans"
FIGURE_DPI = 360
LEGEND_FONT_SIZE = 20

METHOD_STYLES = {
    "classical_reference": {"color": "#000000", "linestyle": "-", "marker": None},
    "subsonic_direct_pinn": {"color": "#D94F91", "linestyle": "--", "marker": "o"},
    "supersonic_direct_pinn": {"color": "#2878B5", "linestyle": "--", "marker": "o"},
    "idw_initialization": {"color": "#C9A000", "linestyle": "-.", "marker": "s"},
    "nearest_anchor_initialization": {"color": "#29934A", "linestyle": "-.", "marker": "^"},
    "random_initialization": {"color": "#D62728", "linestyle": "-.", "marker": "x"},
    "subsonic_pinn_seeded_shooting": {"color": "#D94F91", "linestyle": "--", "marker": "D"},
    "supersonic_pinn_seeded_shooting": {"color": "#2878B5", "linestyle": "--", "marker": "D"},
    "idw_seeded_shooting": {"color": "#C9A000", "linestyle": "--", "marker": "s"},
    "nearest_anchor_shooting": {"color": "#29934A", "linestyle": "--", "marker": "^"},
    "random_shooting": {"color": "#D62728", "linestyle": "--", "marker": "x"},
}

SECONDARY_COLORS = (
    "#6A4C93", "#00A6A6", "#F28E2B", "#7F7F7F", "#8CB369", "#B56576"
)

RC_PARAMS = {
    "font.family": FONT_FAMILY,
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": LEGEND_FONT_SIZE,
    "figure.titlesize": 20,
    "lines.linewidth": 2.2,
    "lines.markersize": 7.0,
    "axes.linewidth": 1.0,
    "savefig.dpi": FIGURE_DPI,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "dejavusans",
}


def apply_publication_style() -> None:
    """Apply the centralized, deterministic Matplotlib publication style."""
    mpl.rcParams.update(RC_PARAMS)


def assert_title_free(figure) -> None:
    """Reject publication figures that contain a general title.

    Short panel headings remain permitted when they carry scientific meaning.
    The manuscript caption, rather than a figure-level title, supplies the
    overall description.
    """
    if figure._suptitle is not None and figure._suptitle.get_text().strip():
        raise ValueError("Publication figures must not contain a suptitle")


def export_publication_figure(figure, output_stem: Path, formats: Iterable[str] = ("pdf", "png", "svg")) -> list[Path]:
    """Validate and export one title-free figure in all publication formats."""
    assert_title_free(figure)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for extension in formats:
        extension = extension.lower().lstrip(".")
        if extension not in {"pdf", "png", "svg"}:
            raise ValueError(f"Unsupported publication format: {extension}")
        path = output_stem.with_suffix(f".{extension}")
        figure.savefig(path, dpi=FIGURE_DPI if extension == "png" else None, bbox_inches="tight", facecolor="white")
        paths.append(path)
    return paths
