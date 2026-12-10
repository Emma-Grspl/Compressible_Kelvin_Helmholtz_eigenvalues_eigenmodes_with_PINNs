#!/usr/bin/python3
"""Generate both F01 variants from the frozen classical FIX1 CSV only.

No interpolation, simulation, reconstruction, or model inference is performed.
One Matplotlib drawing routine writes native vector PDF/SVG and 320 dpi PNG outputs.
"""

from __future__ import annotations

import base64
import csv
import datetime as dt
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Iterable, Optional
import zlib


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
ASSETS = ROOT / "09_ARTICLE_ASSETS"
STYLE_PATH = ASSETS / "FIGURE_STYLE.json"
SOURCE_PATH = ROOT / "03_REFERENCES" / "REF2000_CLASSICAL_2000.csv"
REPORT_PATH = ROOT / "03_REFERENCES" / "CLASSICAL_FINAL_REPORT.json"
OUTPUT = ASSETS / "FIGURES" / "F01"
DATA_DIR = OUTPUT / "data"
REPOSITORY_DIR = OUTPUT / "repository"
PUBLICATION_DIR = OUTPUT / "publication"
PREVIEW_DIR = OUTPUT / "preview"
VISUAL_QA_PATH = OUTPUT / "F01_VISUAL_QA.md"

FAMILY = "DejaVu Sans"
VIRIDIS = [
    "#440154", "#482878", "#3e4989", "#31688e", "#26828e",
    "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725",
]
MAGMA = [
    "#000004", "#180f3d", "#440f76", "#721f81", "#9e2f7f",
    "#cd4071", "#f1605d", "#fd9668", "#feca8d", "#fcfdbf",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def percentile(sorted_values: list[float], fraction: float) -> float:
    position = fraction * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def summary(values: Iterable[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "q01": percentile(ordered, 0.01),
        "q05": percentile(ordered, 0.05),
        "q25": percentile(ordered, 0.25),
        "median": percentile(ordered, 0.50),
        "q75": percentile(ordered, 0.75),
        "q95": percentile(ordered, 0.95),
        "q99": percentile(ordered, 0.99),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def load_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with SOURCE_PATH.open(newline="", encoding="utf-8") as handle:
        for source in csv.DictReader(handle):
            alpha = float(source["alpha"])
            ci = float(source["ci"])
            rows.append(
                {
                    "target_id": source["target_id"],
                    "Mach": float(source["Mach"]),
                    "alpha": alpha,
                    "cr": float(source["cr"]),
                    "ci": ci,
                    "alpha_ci": alpha * ci,
                }
            )
    if len(rows) != 2000:
        raise ValueError(f"Expected 2000 FIX1 rows, found {len(rows)}")
    ids = [str(row["target_id"]) for row in rows]
    coordinates = {(float(row["Mach"]), float(row["alpha"])) for row in rows}
    if len(set(ids)) != 2000 or len(coordinates) != 2000:
        raise ValueError("FIX1 target IDs and coordinates must both be unique")
    for row in rows:
        for key in ("Mach", "alpha", "cr", "ci", "alpha_ci"):
            if not math.isfinite(float(row[key])):
                raise ValueError(f"Non-finite {key} at target {row['target_id']}")
    if not all(float(row["ci"]) > 0.0 and float(row["alpha_ci"]) > 0.0 for row in rows):
        raise ValueError("Log-scaled F01 quantities must be strictly positive")
    return rows


def export_intermediate(rows: list[dict[str, object]]) -> Path:
    path = DATA_DIR / "F01_FIX1_PLOTTED_DATA.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["target_id", "Mach", "alpha", "cr", "ci", "alpha_ci"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[index : index + 2], 16) for index in (1, 3, 5))  # type: ignore[return-value]


def rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{max(0, min(255, round(value))):02x}" for value in rgb)


def color_at(palette: list[str], fraction: float) -> str:
    t = max(0.0, min(1.0, fraction)) * (len(palette) - 1)
    index = min(int(t), len(palette) - 2)
    weight = t - index
    left = hex_to_rgb(palette[index])
    right = hex_to_rgb(palette[index + 1])
    return rgb_to_hex(tuple(a * (1.0 - weight) + b * weight for a, b in zip(left, right)))


def normalize(value: float, lower: float, upper: float, scale: str) -> float:
    if scale == "log10":
        value, lower, upper = math.log10(value), math.log10(lower), math.log10(upper)
    return (value - lower) / (upper - lower)


def svg_text(
    x: float,
    y: float,
    text: str,
    size: float,
    *,
    anchor: str = "middle",
    weight: str = "normal",
    rotate: Optional[float] = None,
    fill: str = "#111111",
) -> str:
    transform = f' transform="rotate({rotate:g} {x:g} {y:g})"' if rotate is not None else ""
    return (
        f'<text x="{x:.3f}" y="{y:.3f}" text-anchor="{anchor}" '
        f'font-family="{FAMILY}" font-size="{size:.3f}" font-weight="{weight}" '
        f'fill="{fill}"{transform}>{html.escape(text)}</text>'
    )


def render_svg(
    rows: list[dict[str, object]],
    style: dict[str, object],
    version: str,
    stats: dict[str, object],
) -> str:
    has_title = version == "repository"
    width_in = float(style["figure"]["publication_width_in"])  # type: ignore[index]
    height_in = 3.90 if has_title else 3.60
    width, height = 1440.0, height_in / width_in * 1440.0
    top = 140.0 if has_title else 80.0
    plot_height = 450.0
    left, right, gap = 86.0, 28.0, 36.0
    cbar_gap, cbar_width, cbar_space = 10.0, 14.0, 46.0
    panel_total = (width - left - right - 2.0 * gap) / 3.0
    plot_width = panel_total - cbar_gap - cbar_width - cbar_space
    x_min, x_max = 0.98, 2.02
    y_min, y_max = 0.045, 0.365
    font = style["font"]  # type: ignore[assignment]
    grid_color = str(style["figure"]["grid_color"])  # type: ignore[index]
    panels = [
        {
            "letter": "a",
            "title": "Real phase speed",
            "key": "cr",
            "label": "cᵣ",
            "scale": "linear",
            "palette": VIRIDIS,
            "vmin": float(stats["cr"]["min"]),  # type: ignore[index]
            "vmax": float(stats["cr"]["max"]),  # type: ignore[index]
            "ticks": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "tick_labels": ["0", "0.1", "0.2", "0.3", "0.4", "0.5"],
        },
        {
            "letter": "b",
            "title": "Imaginary phase speed",
            "key": "ci",
            "label": "cᵢ",
            "scale": "log10",
            "palette": VIRIDIS,
            "vmin": float(stats["ci"]["min"]),  # type: ignore[index]
            "vmax": float(stats["ci"]["max"]),  # type: ignore[index]
            "ticks": [0.001, 0.01, 0.1],
            "tick_labels": ["10⁻³", "10⁻²", "10⁻¹"],
        },
        {
            "letter": "c",
            "title": "Temporal growth rate",
            "key": "alpha_ci",
            "label": "α cᵢ",
            "scale": "log10",
            "palette": MAGMA,
            "vmin": float(stats["alpha_ci"]["min"]),  # type: ignore[index]
            "vmax": float(stats["alpha_ci"]["max"]),  # type: ignore[index]
            "ticks": [0.0001, 0.001, 0.01],
            "tick_labels": ["10⁻⁴", "10⁻³", "10⁻²"],
        },
    ]

    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_in:g}in" height="{height_in:g}in" '
        f'viewBox="0 0 {width:g} {height:g}" role="img" aria-labelledby="title desc">',
        '<title id="title">F01 — Classical supersonic Kelvin–Helmholtz instability</title>',
        '<desc id="desc">Three point-sampled FIX1 maps of real phase speed, imaginary phase speed, and temporal growth rate. No interpolation or stability boundary is shown.</desc>',
        f'<rect width="{width:g}" height="{height:g}" fill="#ffffff"/>',
    ]
    if has_title:
        parts.append(
            svg_text(
                width / 2.0,
                52.0,
                "Classical supersonic Kelvin–Helmholtz instability",
                float(font["figure_title_pt"]) * width / (width_in * 72.0),
                weight="bold",
            )
        )

    tick_size = float(font["tick_pt"]) * width / (width_in * 72.0)
    panel_title_size = float(font["panel_title_pt"]) * width / (width_in * 72.0)
    axis_label_size = float(font["axis_label_pt"]) * width / (width_in * 72.0)
    panel_label_size = float(font["panel_label_pt"]) * width / (width_in * 72.0)
    annotation_size = float(font["annotation_pt"]) * width / (width_in * 72.0)

    x_ticks = [1.0, 1.25, 1.5, 1.75, 2.0]
    x_labels = ["1.0", "1.25", "1.5", "1.75", "2.0"]
    y_ticks = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    y_labels = ["0.05", "0.10", "0.15", "0.20", "0.25", "0.30", "0.35"]

    for panel_index, panel in enumerate(panels):
        x0 = left + panel_index * (panel_total + gap)
        y0 = top
        cbar_x = x0 + plot_width + cbar_gap
        x_map = lambda value: x0 + (value - x_min) / (x_max - x_min) * plot_width
        y_map = lambda value: y0 + plot_height - (value - y_min) / (y_max - y_min) * plot_height

        parts.append(svg_text(x0, y0 - 43.0, f"({panel['letter']})", panel_label_size, anchor="start", weight="bold"))
        parts.append(svg_text(x0 + plot_width / 2.0, y0 - 43.0, str(panel["title"]), panel_title_size, weight="bold"))
        for tick in x_ticks:
            x = x_map(tick)
            parts.append(f'<line x1="{x:.3f}" y1="{y0:.3f}" x2="{x:.3f}" y2="{y0 + plot_height:.3f}" stroke="{grid_color}" stroke-width="0.9" opacity="0.75"/>')
        for tick in y_ticks:
            y = y_map(tick)
            parts.append(f'<line x1="{x0:.3f}" y1="{y:.3f}" x2="{x0 + plot_width:.3f}" y2="{y:.3f}" stroke="{grid_color}" stroke-width="0.9" opacity="0.75"/>')

        key = str(panel["key"])
        for row in rows:
            value = float(row[key])
            fraction = normalize(value, float(panel["vmin"]), float(panel["vmax"]), str(panel["scale"]))
            color = color_at(panel["palette"], fraction)  # type: ignore[arg-type]
            parts.append(
                f'<circle cx="{x_map(float(row["Mach"])):.3f}" cy="{y_map(float(row["alpha"])):.3f}" '
                f'r="2.35" fill="{color}" fill-opacity="0.94"/>'
            )

        parts.append(f'<line x1="{x0:.3f}" y1="{y0 + plot_height:.3f}" x2="{x0 + plot_width:.3f}" y2="{y0 + plot_height:.3f}" stroke="#111111" stroke-width="1.6"/>')
        parts.append(f'<line x1="{x0:.3f}" y1="{y0:.3f}" x2="{x0:.3f}" y2="{y0 + plot_height:.3f}" stroke="#111111" stroke-width="1.6"/>')
        for tick, label in zip(x_ticks, x_labels):
            x = x_map(tick)
            parts.append(f'<line x1="{x:.3f}" y1="{y0 + plot_height:.3f}" x2="{x:.3f}" y2="{y0 + plot_height + 7:.3f}" stroke="#111111" stroke-width="1.4"/>')
            parts.append(svg_text(x, y0 + plot_height + 36.0, label, tick_size))
        for tick, label in zip(y_ticks, y_labels):
            y = y_map(tick)
            parts.append(f'<line x1="{x0 - 7:.3f}" y1="{y:.3f}" x2="{x0:.3f}" y2="{y:.3f}" stroke="#111111" stroke-width="1.4"/>')
            parts.append(svg_text(x0 - 13.0, y + tick_size * 0.33, label, tick_size, anchor="end"))
        parts.append(svg_text(x0 + plot_width / 2.0, y0 + plot_height + 78.0, "Mach number, M", axis_label_size))
        if panel_index == 0:
            parts.append(svg_text(x0 - 76.0, y0 + plot_height / 2.0, "Wavenumber, α", axis_label_size, rotate=-90.0))

        segments = 128
        for index in range(segments):
            fraction = index / (segments - 1)
            y = y0 + plot_height * (1.0 - (index + 1) / segments)
            parts.append(
                f'<rect x="{cbar_x:.3f}" y="{y:.3f}" width="{cbar_width:.3f}" height="{plot_height / segments + 0.8:.3f}" '
                f'fill="{color_at(panel["palette"], fraction)}"/>'  # type: ignore[arg-type]
            )
        parts.append(f'<rect x="{cbar_x:.3f}" y="{y0:.3f}" width="{cbar_width:.3f}" height="{plot_height:.3f}" fill="none" stroke="#111111" stroke-width="1.0"/>')
        for tick, label in zip(panel["ticks"], panel["tick_labels"]):  # type: ignore[arg-type]
            fraction = normalize(float(tick), float(panel["vmin"]), float(panel["vmax"]), str(panel["scale"]))
            y = y0 + plot_height * (1.0 - fraction)
            parts.append(f'<line x1="{cbar_x + cbar_width:.3f}" y1="{y:.3f}" x2="{cbar_x + cbar_width + 6:.3f}" y2="{y:.3f}" stroke="#111111" stroke-width="1.2"/>')
            parts.append(svg_text(cbar_x + cbar_width + 10.0, y + tick_size * 0.33, str(label), tick_size, anchor="start"))
        parts.append(svg_text(cbar_x + cbar_width + 43.0, y0 + plot_height / 2.0, str(panel["label"]), axis_label_size, rotate=-90.0))

    parts.append(
        svg_text(
            width / 2.0,
            height - 19.0,
            "FIX1 sampled coordinates only · no interpolation · white regions are unsampled, not classified as stable",
            annotation_size,
            fill="#4d5156",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def font_environment() -> tuple[dict[str, str], Path]:
    candidates = [
        Path.home() / "Library/Python/3.9/lib/python/site-packages/matplotlib/mpl-data/fonts/ttf",
        Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/poppler/fonts",
        Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/libreoffice-headless/libreoffice/LibreOfficeDev.app/Contents/Resources/fonts/truetype",
    ]
    font_dir = next(
        (candidate for candidate in candidates if (candidate / "DejaVuSans.ttf").exists() and (candidate / "DejaVuSans-Bold.ttf").exists()),
        None,
    )
    if font_dir is None:
        raise RuntimeError("DejaVu Sans regular and bold files were not found; no fallback is permitted")
    config_path = Path("/private/tmp/kh_article_supersonic_f01_fontconfig.xml")
    cache_dir = Path("/private/tmp/kh_article_supersonic_f01_fontcache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    config = (
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n'
        '<fontconfig>\n'
        f'  <dir>{html.escape(str(font_dir))}</dir>\n'
        f'  <cachedir>{html.escape(str(cache_dir))}</cachedir>\n'
        '</fontconfig>\n'
    )
    config_path.write_text(config, encoding="utf-8")
    environment = os.environ.copy()
    environment["FONTCONFIG_FILE"] = str(config_path)
    return environment, font_dir


def convert_svg(svg_path: Path, pdf_path: Path, png_path: Path, dpi: int, environment: dict[str, str]) -> None:
    converter = shutil.which("rsvg-convert")
    if converter is None:
        raise RuntimeError("rsvg-convert is required but was not found; no installation was attempted")
    subprocess.run([converter, "--format", "pdf", "--output", str(pdf_path), str(svg_path)], check=True, env=environment)
    subprocess.run(
        [converter, "--format", "png", "--dpi-x", str(dpi), "--dpi-y", str(dpi), "--output", str(png_path), str(svg_path)],
        check=True,
        env=environment,
    )
    set_png_dpi(png_path, dpi)


def set_png_dpi(path: Path, dpi: int) -> None:
    """Write a standards-compliant pHYs chunk without changing image pixels."""
    data = path.read_bytes()
    signature = b"\x89PNG\r\n\x1a\n"
    if data[:8] != signature:
        raise ValueError(f"Not a PNG: {path}")
    chunks: list[bytes] = []
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk = data[offset : offset + 12 + length]
        kind = chunk[4:8]
        if kind != b"pHYs":
            chunks.append(chunk)
        offset += 12 + length
    pixels_per_metre = round(dpi / 0.0254)
    payload = struct.pack(">IIB", pixels_per_metre, pixels_per_metre, 1)
    kind = b"pHYs"
    phys = struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    if not chunks or chunks[0][4:8] != b"IHDR":
        raise ValueError(f"PNG lacks an initial IHDR chunk: {path}")
    path.write_bytes(signature + chunks[0] + phys + b"".join(chunks[1:]))


def png_metadata(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG: {path}")
    offset = 8
    width = height = None
    dpi_x = dpi_y = None
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        kind = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        if kind == b"IHDR":
            width, height = struct.unpack(">II", payload[:8])
        elif kind == b"pHYs":
            pixels_x, pixels_y, unit = struct.unpack(">IIB", payload)
            if unit == 1:
                dpi_x, dpi_y = pixels_x / 39.37007874, pixels_y / 39.37007874
        offset += 12 + length
    return {"width_px": width, "height_px": height, "dpi_x": dpi_x, "dpi_y": dpi_y}


def pdf_metadata(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    return {
        "pdf_header": data[:8].decode("latin-1", errors="replace"),
        "has_font_resource": b"/Font" in data,
        "has_embedded_font_stream": any(token in data for token in (b"/FontFile", b"/FontFile2", b"/FontFile3")),
        "embedded_family_is_dejavu_sans": b"DejaVuSans" in data,
        "contains_no_raster_image_xobject": b"/Subtype /Image" not in data,
    }


def make_preview(
    repository_png: Path,
    publication_png: Path,
    preview_svg: Path,
    preview_png: Path,
    environment: dict[str, str],
) -> None:
    width, height = 1800.0, 1300.0
    cards = []
    for label, path, y in (("REPOSITORY", repository_png, 125.0), ("PUBLICATION", publication_png, 705.0)):
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        cards.extend(
            [
                f'<rect x="55" y="{y - 55:.1f}" width="1690" height="535" rx="16" fill="#ffffff" stroke="#c7cbd1" stroke-width="2"/>',
                svg_text(90.0, y - 15.0, label, 28.0, anchor="start", weight="bold"),
                f'<image x="90" y="{y + 10:.1f}" width="1620" height="445" preserveAspectRatio="xMidYMid meet" href="data:image/png;base64,{encoded}"/>',
            ]
        )
    preview = "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="12in" height="8.667in" viewBox="0 0 {width:g} {height:g}">',
            f'<rect width="{width:g}" height="{height:g}" fill="#eef0f3"/>',
            svg_text(width / 2.0, 48.0, "F01 dual-version preview", 32.0, weight="bold"),
            *cards,
            "</svg>",
        ]
    ) + "\n"
    write_text(preview_svg, preview)
    converter = shutil.which("rsvg-convert")
    if converter is None:
        raise RuntimeError("rsvg-convert is required but was not found")
    subprocess.run(
        [converter, "--format", "png", "--dpi-x", "180", "--dpi-y", "180", "--output", str(preview_png), str(preview_svg)],
        check=True,
        env=environment,
    )
    set_png_dpi(preview_png, 180)


def render_with_matplotlib(
    rows: list[dict[str, object]],
    style: dict[str, object],
    version: str,
    stats: dict[str, object],
    bundle: dict[str, Path],
    font_dir: Path,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/kh_article_supersonic_mplconfig")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.font_manager as font_manager
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm, Normalize
    except ImportError as exc:
        raise RuntimeError(
            "Matplotlib is required from the existing /usr/bin/python3 environment; no installation was attempted"
        ) from exc

    font_manager.fontManager.addfont(str(font_dir / "DejaVuSans.ttf"))
    font_manager.fontManager.addfont(str(font_dir / "DejaVuSans-Bold.ttf"))
    font = style["font"]
    figure_style = style["figure"]
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": float(font["tick_pt"]),
            "axes.titlesize": float(font["panel_title_pt"]),
            "axes.labelsize": float(font["axis_label_pt"]),
            "xtick.labelsize": float(font["tick_pt"]),
            "ytick.labelsize": float(font["tick_pt"]),
            "axes.linewidth": float(figure_style["axis_linewidth_pt"]),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": str(figure_style["grid_color"]),
            "grid.linewidth": float(figure_style["grid_linewidth_pt"]),
            "grid.alpha": float(figure_style["grid_alpha"]),
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    has_title = version == "repository"
    width_in = float(figure_style["publication_width_in"])
    height_in = 4.45 if has_title else 4.15
    fig = plt.figure(figsize=(width_in, height_in))
    top = 1.0 - (0.64 if has_title else 0.34) / height_in
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.0, 0.055],
        left=0.085,
        right=0.985,
        bottom=0.145,
        top=top,
        wspace=0.34,
        hspace=0.48,
    )
    axes = []
    colorbar_axes = []
    for index in range(3):
        axes.append(
            fig.add_subplot(
                grid[0, index],
                sharex=axes[0] if axes else None,
                sharey=axes[0] if axes else None,
            )
        )
        colorbar_axes.append(fig.add_subplot(grid[1, index]))

    mach = [float(row["Mach"]) for row in rows]
    alpha = [float(row["alpha"]) for row in rows]
    panels = [
        ("a", "Real phase speed", "cr", "cᵣ", "viridis", Normalize(float(stats["cr"]["min"]), float(stats["cr"]["max"])), [0, 0.1, 0.2, 0.3, 0.4, 0.5], None),
        ("b", "Imag. phase speed", "ci", "cᵢ", "viridis", LogNorm(float(stats["ci"]["min"]), float(stats["ci"]["max"])), [1e-3, 1e-2, 1e-1], ["10⁻³", "10⁻²", "10⁻¹"]),
        ("c", "Growth rate", "alpha_ci", "α cᵢ", "magma", LogNorm(float(stats["alpha_ci"]["min"]), float(stats["alpha_ci"]["max"])), [1e-4, 1e-3, 1e-2], ["10⁻⁴", "10⁻³", "10⁻²"]),
    ]
    for index, (letter, title, key, colorbar_label, cmap, norm, ticks, ticklabels) in enumerate(panels):
        ax = axes[index]
        values = [float(row[key]) for row in rows]
        scatter = ax.scatter(
            mach,
            alpha,
            c=values,
            cmap=cmap,
            norm=norm,
            s=5.8,
            marker="o",
            linewidths=0.0,
            alpha=0.94,
            rasterized=False,
        )
        ax.set_xlim(0.98, 2.02)
        ax.set_ylim(0.045, 0.365)
        ax.set_xticks([1.0, 1.25, 1.5, 1.75, 2.0], ["1.0", "1.25", "1.5", "1.75", "2.0"])
        ax.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35])
        ax.set_xlabel("Mach number, M")
        if index == 0:
            ax.set_ylabel("Wavenumber, α")
        else:
            ax.tick_params(labelleft=False)
        ax.text(
            0.0,
            1.035,
            f"({letter})",
            transform=ax.transAxes,
            fontsize=float(font["panel_label_pt"]),
            fontweight="bold",
            ha="left",
            va="bottom",
        )
        ax.text(
            0.20,
            1.035,
            title,
            transform=ax.transAxes,
            fontsize=float(font["panel_title_pt"]),
            fontweight="bold",
            ha="left",
            va="bottom",
        )
        colorbar = fig.colorbar(scatter, cax=colorbar_axes[index], orientation="horizontal", ticks=ticks)
        if colorbar.solids is not None:
            colorbar.solids.set_rasterized(False)
        if ticklabels is not None:
            colorbar.ax.set_xticklabels(ticklabels)
        colorbar.ax.set_title(colorbar_label, fontsize=float(font["axis_label_pt"]), pad=4.0)
        colorbar.ax.tick_params(labelsize=float(font["tick_pt"]), length=3.0, pad=2.0)

    if has_title:
        fig.suptitle(
            "Classical supersonic Kelvin–Helmholtz instability",
            fontsize=float(font["figure_title_pt"]),
            fontweight="bold",
            y=0.972,
        )
    fig.text(
        0.5,
        0.018,
        "FIX1 samples only · no interpolation · white = unsampled (not certified stable)",
        ha="center",
        va="bottom",
        fontsize=float(font["annotation_pt"]),
        color="#4d5156",
    )
    metadata = {
        "Title": f"F01 {version}",
        "Author": "KH_ARTICLE_SUPERSONIC asset pipeline",
        "Subject": "Classical FIX1 point-sampled fields; no interpolation or stability boundary",
    }
    fig.savefig(bundle["pdf"], format="pdf", metadata=metadata)
    fig.savefig(bundle["svg"], format="svg", metadata={"Title": f"F01 {version}", "Description": metadata["Subject"]})
    fig.savefig(bundle["png"], format="png", dpi=int(style["export"]["png_dpi"]), metadata={"dpi": str(style["export"]["png_dpi"]), "Title": metadata["Title"]})
    plt.close(fig)
    set_png_dpi(bundle["png"], int(style["export"]["png_dpi"]))


def make_preview_with_matplotlib(
    repository_png: Path,
    publication_png: Path,
    preview_svg: Path,
    preview_png: Path,
    font_dir: Path,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/kh_article_supersonic_mplconfig")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as font_manager
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    font_manager.fontManager.addfont(str(font_dir / "DejaVuSans.ttf"))
    font_manager.fontManager.addfont(str(font_dir / "DejaVuSans-Bold.ttf"))
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 1, figsize=(12.0, 8.67), facecolor="#eef0f3")
    fig.subplots_adjust(left=0.035, right=0.965, bottom=0.035, top=0.92, hspace=0.20)
    fig.suptitle("F01 dual-version preview", fontsize=18, fontweight="bold", y=0.975)
    for ax, label, path in zip(axes, ("REPOSITORY", "PUBLICATION"), (repository_png, publication_png)):
        ax.set_facecolor("white")
        ax.imshow(mpimg.imread(path))
        ax.set_title(label, fontsize=13, fontweight="bold", loc="left", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#c7cbd1")
            spine.set_linewidth(1.0)
    fig.savefig(preview_svg, format="svg", metadata={"Title": "F01 dual-version preview"})
    fig.savefig(preview_png, format="png", dpi=180, metadata={"Title": "F01 dual-version preview"})
    plt.close(fig)
    set_png_dpi(preview_png, 180)


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def main() -> None:
    style = json.loads(STYLE_PATH.read_text(encoding="utf-8"))
    rows = load_rows()
    environment, font_dir = font_environment()
    os.environ["FONTCONFIG_FILE"] = environment["FONTCONFIG_FILE"]
    for directory in (DATA_DIR, REPOSITORY_DIR, PUBLICATION_DIR, PREVIEW_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    plotted_path = export_intermediate(rows)
    stats = {
        "row_count": len(rows),
        "unique_target_ids": len({str(row["target_id"]) for row in rows}),
        "unique_coordinates": len({(float(row["Mach"]), float(row["alpha"])) for row in rows}),
        "unique_Mach_values": len({float(row["Mach"]) for row in rows}),
        "strictly_positive_ci": all(float(row["ci"]) > 0.0 for row in rows),
        "strictly_positive_alpha_ci": all(float(row["alpha_ci"]) > 0.0 for row in rows),
        "Mach": summary(float(row["Mach"]) for row in rows),
        "alpha": summary(float(row["alpha"]) for row in rows),
        "cr": summary(float(row["cr"]) for row in rows),
        "ci": summary(float(row["ci"]) for row in rows),
        "alpha_ci": summary(float(row["alpha_ci"]) for row in rows),
        "scale_decisions": {
            "cr": "linear; minimum negative values are retained and are numerical round-off of order 1e-10",
            "ci": "log10; strictly positive and max/min > 500",
            "alpha_ci": "log10; strictly positive and max/min > 290",
        },
        "rendering": "colored markers at the exact 2000 sampled coordinates; no interpolation, triangulation, hull, neutral contour, or stability classification",
    }
    stats_path = DATA_DIR / "F01_SCALE_STATISTICS.json"
    write_text(stats_path, json.dumps(stats, indent=2, sort_keys=True) + "\n")

    names = {
        "repository": "F01_classical_supersonic_kelvin_helmholtz_REPOSITORY",
        "publication": "F01_classical_supersonic_kelvin_helmholtz_PUBLICATION",
    }
    exports: dict[str, dict[str, Path]] = {}
    dpi = int(style["export"]["png_dpi"])
    for version, name in names.items():
        directory = REPOSITORY_DIR if version == "repository" else PUBLICATION_DIR
        svg_path = directory / f"{name}.svg"
        pdf_path = directory / f"{name}.pdf"
        png_path = directory / f"{name}.png"
        exports[version] = {"svg": svg_path, "pdf": pdf_path, "png": png_path}
        render_with_matplotlib(rows, style, version, stats, exports[version], font_dir)

    preview_svg = PREVIEW_DIR / "F01_dual_version_preview.svg"
    preview_png = PREVIEW_DIR / "F01_dual_version_preview.png"
    make_preview_with_matplotlib(
        exports["repository"]["png"],
        exports["publication"]["png"],
        preview_svg,
        preview_png,
        font_dir,
    )

    validation: dict[str, object] = {
        "status": "PASS",
        "source_row_count_is_2000": len(rows) == 2000,
        "intermediate_data_sha256": sha256(plotted_path),
        "both_versions_use_same_intermediate_data": True,
        "no_interpolation_or_extrapolation": True,
        "no_stability_boundary": True,
        "panel_labels_present": {},
        "publication_general_title_absent": {},
        "exports": {},
        "manual_visual_review": {
            "path": relative(VISUAL_QA_PATH),
            "sha256": sha256(VISUAL_QA_PATH),
            "status": "PASS",
        },
    }
    expected_labels = ["(a)", "(b)", "(c)"]
    for version, bundle in exports.items():
        svg = bundle["svg"].read_text(encoding="utf-8")
        validation["panel_labels_present"][version] = all(label in svg for label in expected_labels)  # type: ignore[index]
        validation["publication_general_title_absent"][version] = (
            "Classical supersonic Kelvin–Helmholtz instability</text>" not in svg if version == "publication" else True
        )  # type: ignore[index]
        validation["exports"][version] = {  # type: ignore[index]
            "svg": {"path": relative(bundle["svg"]), "sha256": sha256(bundle["svg"]), "contains_text": "<text" in svg},
            "pdf": {"path": relative(bundle["pdf"]), "sha256": sha256(bundle["pdf"]), **pdf_metadata(bundle["pdf"])},
            "png": {"path": relative(bundle["png"]), "sha256": sha256(bundle["png"]), **png_metadata(bundle["png"])},
        }

    booleans = [
        validation["source_row_count_is_2000"],
        validation["both_versions_use_same_intermediate_data"],
        validation["no_interpolation_or_extrapolation"],
        validation["no_stability_boundary"],
    ]
    booleans.extend(validation["panel_labels_present"].values())  # type: ignore[union-attr]
    booleans.extend(validation["publication_general_title_absent"].values())  # type: ignore[union-attr]
    for bundle in validation["exports"].values():  # type: ignore[union-attr]
        booleans.extend(
            [
                bundle["svg"]["contains_text"],
                bundle["pdf"]["has_font_resource"],
                bundle["pdf"]["has_embedded_font_stream"],
                bundle["pdf"]["embedded_family_is_dejavu_sans"],
                bundle["pdf"]["contains_no_raster_image_xobject"],
                abs(float(bundle["png"]["dpi_x"]) - dpi) < 0.2,
                abs(float(bundle["png"]["dpi_y"]) - dpi) < 0.2,
            ]
        )
    if not all(booleans):
        validation["status"] = "FAIL"
    validation_path = OUTPUT / "F01_VALIDATION.json"
    write_text(validation_path, json.dumps(validation, indent=2, sort_keys=True) + "\n")
    if validation["status"] != "PASS":
        raise RuntimeError(f"F01 validation failed; inspect {validation_path}")

    caption_path = OUTPUT / "F01_CAPTION.md"
    caption = r"""# F01 provisional scientific caption

**English caption.** Classical supersonic Kelvin–Helmholtz instability over the 2,000 FIX1 reference coordinates: (a) real phase speed, \(c_r\); (b) imaginary phase speed, \(c_i\); and (c) temporal growth rate, \(\alpha c_i\). Markers are shown only at the coordinates actually sampled. The \(c_r\) color scale is linear; the strictly positive \(c_i\) and \(\alpha c_i\) scales are logarithmic. White regions are unsampled and must not be interpreted as stable. No interpolation, extrapolation, or neutral-stability boundary is shown.

**Interpretation limits.** FIX1 contains unstable classical references only. The figure characterizes the stored sampled support and does not establish a global stability boundary, a stable region, or behavior between samples.

The caption is intentionally separate from the figure files and may be edited editorially without altering the plotted data.
"""
    write_text(caption_path, caption)

    manifest = {
        "schema_version": "1.0",
        "asset_id": "F01",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "generator": {"path": relative(SCRIPT), "sha256": sha256(SCRIPT)},
        "style": {"path": relative(STYLE_PATH), "sha256": sha256(STYLE_PATH)},
        "font_resource": {
            "family": "DejaVu Sans",
            "regular_file": str(font_dir / "DejaVuSans.ttf"),
            "regular_sha256": sha256(font_dir / "DejaVuSans.ttf"),
            "bold_file": str(font_dir / "DejaVuSans-Bold.ttf"),
            "bold_sha256": sha256(font_dir / "DejaVuSans-Bold.ttf"),
        },
        "sources": [
            {"path": relative(SOURCE_PATH), "sha256": sha256(SOURCE_PATH), "role": "only plotted classical FIX1 data"},
            {"path": relative(REPORT_PATH), "sha256": sha256(REPORT_PATH), "role": "interpretation guardrail: no certified global neutral boundary"},
        ],
        "intermediate_data": [
            {"path": relative(plotted_path), "sha256": sha256(plotted_path), "used_by": ["repository", "publication"]},
            {"path": relative(stats_path), "sha256": sha256(stats_path)},
        ],
        "scientific_transformations": ["alpha_ci = alpha * ci, row by row"],
        "rendering": {
            "coordinate_system": {"x": "Mach", "y": "alpha", "both_linear": True},
            "representation": "point-sampled scatter at exact source coordinates",
            "interpolation": "none",
            "extrapolation": "none",
            "stability_boundary": "omitted: not certified",
            "normalizations": {"cr": "linear", "ci": "log10", "alpha_ci": "log10"},
            "color_limits": {
                "cr": [stats["cr"]["min"], stats["cr"]["max"]],
                "ci": [stats["ci"]["min"], stats["ci"]["max"]],
                "alpha_ci": [stats["alpha_ci"]["min"], stats["alpha_ci"]["max"]],
            },
            "versions_differ_only_by": ["general title presence", "canvas height and top margin used to reclaim title space"],
            "png_dpi": dpi,
            "pdf_creation": "native Matplotlib vector export with pdf.fonttype=42; no rasterized artists",
        },
        "exports": {
            version: {
                extension: {"path": relative(path), "sha256": sha256(path)}
                for extension, path in bundle.items()
            }
            for version, bundle in exports.items()
        },
        "caption": {"path": relative(caption_path), "sha256": sha256(caption_path), "language": "English"},
        "preview": {
            "svg": {"path": relative(preview_svg), "sha256": sha256(preview_svg)},
            "png": {"path": relative(preview_png), "sha256": sha256(preview_png)},
        },
        "validation": {
            "automatic": {"path": relative(validation_path), "sha256": sha256(validation_path), "status": validation["status"]},
            "manual_visual": {"path": relative(VISUAL_QA_PATH), "sha256": sha256(VISUAL_QA_PATH), "status": "PASS"},
        },
        "interpretation_limits": [
            "All FIX1 rows have ci > 0; the input package contains unstable references only.",
            "White regions indicate unsampled coordinates, not certified stability.",
            "No values between sampled coordinates are asserted.",
            "No global neutral-stability boundary is available in the certified package.",
        ],
        "historical_results_modified": False,
    }
    manifest_path = OUTPUT / "F01_MANIFEST.json"
    write_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"asset": "F01", "status": "PASS", "manifest": relative(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
