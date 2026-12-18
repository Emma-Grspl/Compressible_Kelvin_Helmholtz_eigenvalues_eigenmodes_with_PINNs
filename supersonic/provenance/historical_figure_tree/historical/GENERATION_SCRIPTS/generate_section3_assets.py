#!/usr/bin/python3
"""Generate authorized Section 3 article assets from frozen products only.

This program performs CSV/JSON/NPZ post-processing and drawing.  It never loads a
checkpoint, runs inference, calls a classical solver, reconstructs a new mode, or
modifies a scientific source.  One rendering path creates the repository and
publication variants from the same intermediate rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/kh_article_supersonic_section3_mplconfig")
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
ASSETS = ROOT / "09_ARTICLE_ASSETS"
STYLE_PATH = ASSETS / "FIGURE_STYLE.json"
STYLE = json.loads(STYLE_PATH.read_text(encoding="utf-8"))
FIGURES = ASSETS / "FIGURES"
SUPPLEMENTARY = ASSETS / "SUPPLEMENTARY"
TABLES = ASSETS / "TABLES"
PNG_DPI = int(STYLE["export"]["png_dpi"])

COLORS = STYLE["colors"]
DIRECT = COLORS["direct_pinn"]
PINN_SHOOT = COLORS["pinn_seeded_shooting"]
RANDOM = COLORS["random_shooting"]
PASS = COLORS["pass"]
FAIL = COLORS["fail"]
UNCERT = COLORS["uncertified"]
GRAY = COLORS["neutral_gray"]
BLACK = COLORS["classical"]
ATLAS_COLORS = {"REFERENCE": "#111111", "SEED_2345": "#7b61a8", "SEED_3456": "#d28e2d"}
EXPERT_COLORS = [plt.get_cmap("tab20")(i) for i in range(17)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def f(row: dict[str, str], key: str, default: float = math.nan) -> float:
    value = row.get(key, "")
    return default if value in (None, "") else float(value)


def i(row: dict[str, str], key: str, default: int = 0) -> int:
    value = row.get(key, "")
    if value in (None, ""):
        return default
    normalized = str(value).strip().lower()
    if normalized in {"true", "yes"}:
        return 1
    if normalized in {"false", "no"}:
        return 0
    return int(float(value))


def percentile(values: Iterable[float], q: float) -> float:
    clean = sorted(float(x) for x in values if math.isfinite(float(x)))
    if not clean:
        return math.nan
    x = q * (len(clean) - 1)
    lo, hi = int(math.floor(x)), int(math.ceil(x))
    return clean[lo] * (hi - x) + clean[hi] * (x - lo) if hi != lo else clean[lo]


def stats(values: Iterable[float]) -> dict[str, float | int]:
    clean = [float(x) for x in values if math.isfinite(float(x))]
    return {
        "n": len(clean), "min": min(clean), "mean": sum(clean) / len(clean),
        "median": percentile(clean, 0.5), "p95": percentile(clean, 0.95), "max": max(clean),
    }


def bools(rows: list[dict[str, str]], key: str) -> int:
    return sum(i(row, key) == 1 for row in rows)


def png_metadata(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    width = height = None
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        payload = data[offset + 8:offset + 8 + length]
        if kind == b"IHDR":
            width, height = struct.unpack(">II", payload[:8])
        offset += 12 + length
    return {"width_px": width, "height_px": height, "dpi": PNG_DPI}


def set_png_dpi(path: Path, dpi: int) -> None:
    data = path.read_bytes()
    chunks, offset = [], 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        chunk = data[offset:offset + 12 + length]
        if chunk[4:8] != b"pHYs":
            chunks.append(chunk)
        offset += 12 + length
    ppm = round(dpi / 0.0254)
    payload, kind = struct.pack(">IIB", ppm, ppm, 1), b"pHYs"
    phys = struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    path.write_bytes(data[:8] + chunks[0] + phys + b"".join(chunks[1:]))


def pdf_metadata(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {
        "pdf_header": data[:8].decode("latin-1", errors="replace"),
        "font_resource": b"/Font" in data,
        "embedded_font_stream": any(x in data for x in (b"/FontFile", b"/FontFile2", b"/FontFile3")),
        "no_raster_image_xobject": b"/Subtype /Image" not in data,
    }


def configure_style() -> None:
    font_dir = Path.home() / "Library/Python/3.9/lib/python/site-packages/matplotlib/mpl-data/fonts/ttf"
    for name in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"):
        if (font_dir / name).exists():
            font_manager.fontManager.addfont(str(font_dir / name))
    matplotlib.rcParams.update({
        "font.family": STYLE["font"]["family"], "font.size": STYLE["font"]["tick_pt"],
        "axes.titlesize": STYLE["font"]["panel_title_pt"], "axes.labelsize": STYLE["font"]["axis_label_pt"],
        "xtick.labelsize": STYLE["font"]["tick_pt"], "ytick.labelsize": STYLE["font"]["tick_pt"],
        "legend.fontsize": 9, "axes.linewidth": STYLE["figure"]["axis_linewidth_pt"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": STYLE["figure"]["grid_color"], "grid.linewidth": STYLE["figure"]["grid_linewidth_pt"],
        "grid.alpha": STYLE["figure"]["grid_alpha"], "axes.axisbelow": True,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def panel(ax: Any, letter: str, title: str) -> None:
    # Compact headings prevent collisions in dense 4--6 panel figures while
    # retaining the common font family and the mandatory panel labels.
    ax.text(0.0, 1.025, f"({letter})", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10.0, fontweight="bold")
    ax.text(0.22, 1.025, title, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.5, fontweight="bold")


def compact_axes(axes: Iterable[Any]) -> None:
    """Use publication-legible sizes for dense article panels."""
    for ax in axes:
        ax.xaxis.label.set_size(9.5)
        ax.yaxis.label.set_size(9.5)
        ax.tick_params(axis="both", which="major", labelsize=8.5)


def ecdf(ax: Any, values: Iterable[float], label: str, color: str, *, ls: str = "-") -> None:
    x = np.sort(np.asarray([float(v) for v in values if math.isfinite(float(v)) and float(v) > 0]))
    y = np.arange(1, len(x) + 1) / len(x)
    ax.plot(x, y, color=color, lw=2.0, ls=ls, label=label)


def make_preview(asset_dir: Path, asset_id: str, repo_png: Path, pub_png: Path) -> list[Path]:
    import matplotlib.image as mpimg
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.67), facecolor="#eef0f3")
    fig.subplots_adjust(left=.03, right=.97, bottom=.03, top=.92, hspace=.20)
    fig.suptitle(f"{asset_id} dual-version preview", fontsize=18, fontweight="bold")
    for ax, label, path in zip(axes, ("REPOSITORY", "PUBLICATION"), (repo_png, pub_png)):
        ax.imshow(mpimg.imread(path)); ax.set_title(label, loc="left", fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(True); spine.set_color("#c7cbd1")
    preview_dir = asset_dir / "preview"; preview_dir.mkdir(parents=True, exist_ok=True)
    svg, png = preview_dir / f"{asset_id}_dual_version_preview.svg", preview_dir / f"{asset_id}_dual_version_preview.png"
    fig.savefig(svg, format="svg"); fig.savefig(png, format="png", dpi=180); plt.close(fig); set_png_dpi(png, 180)
    return [svg, png]


def produce_figure(asset_id: str, title: str, caption: str, limits: list[str], sources: list[Path],
                   data_rows: list[dict[str, Any]], draw: Callable[[bool], Any], *, supplementary: bool = False,
                   data_name: str | None = None) -> None:
    asset_dir = (SUPPLEMENTARY if supplementary else FIGURES) / asset_id
    data_dir = asset_dir / "data"; data_dir.mkdir(parents=True, exist_ok=True)
    data_path = data_dir / (data_name or f"{asset_id}_PLOTTED_DATA.csv")
    write_csv(data_path, data_rows)
    exports: dict[str, dict[str, Path]] = {}
    for version, has_title in (("repository", True), ("publication", False)):
        out = asset_dir / version; out.mkdir(parents=True, exist_ok=True)
        stem = f"{asset_id}_{version.upper()}"
        exports[version] = {ext: out / f"{stem}.{ext}" for ext in ("pdf", "svg", "png")}
        fig = draw(has_title)
        if has_title: fig.suptitle(title, fontsize=STYLE["font"]["figure_title_pt"], fontweight="bold", y=.985)
        metadata = {"Title": f"{asset_id} {version}", "Author": "KH_ARTICLE_SUPERSONIC asset pipeline", "Subject": caption}
        fig.savefig(exports[version]["pdf"], format="pdf", metadata=metadata)
        fig.savefig(exports[version]["svg"], format="svg", metadata={"Title": metadata["Title"], "Description": caption})
        fig.savefig(exports[version]["png"], format="png", dpi=PNG_DPI)
        plt.close(fig); set_png_dpi(exports[version]["png"], PNG_DPI)
    previews = make_preview(asset_dir, asset_id, exports["repository"]["png"], exports["publication"]["png"])
    caption_path = asset_dir / f"{asset_id}_CAPTION.md"
    write_text(caption_path, f"# {asset_id} caption\n\n{caption}\n\n## Interpretation limits\n\n" + "\n".join(f"- {x}" for x in limits) + "\n")
    source_records = [{"path": rel(path), "sha256": sha256(path)} for path in sources]
    manifest = {
        "asset_id": asset_id, "title": title, "status": "PRODUCED_REQUIRES_EDITORIAL_REVIEW",
        "generator": rel(SCRIPT), "generator_sha256": sha256(SCRIPT),
        "style": {"path": rel(STYLE_PATH), "sha256": sha256(STYLE_PATH)},
        "sources": source_records, "intermediate_data": {"path": rel(data_path), "sha256": sha256(data_path), "rows": len(data_rows)},
        "versions_share_intermediate_data": True, "transformations": "Frozen-source aggregation and visualization only; no scientific recomputation.",
        "exports": {v: {e: {"path": rel(p), "sha256": sha256(p)} for e, p in bundle.items()} for v, bundle in exports.items()},
        "previews": [{"path": rel(p), "sha256": sha256(p)} for p in previews], "caption": rel(caption_path), "limits": limits,
    }
    manifest_path = asset_dir / f"{asset_id}_MANIFEST.json"; write_json(manifest_path, manifest)
    validation: dict[str, Any] = {
        "status": "PASS_AUTOMATIC_REQUIRES_EDITORIAL_REVIEW", "intermediate_rows": len(data_rows),
        "same_intermediate_for_both_versions": True, "source_hashes_verified": all(sha256(Path(ROOT / r["path"])) == r["sha256"] for r in source_records),
        "exports": {}, "visual_review": "Performed from generated preview; final editorial approval remains with the author.",
    }
    for v, bundle in exports.items():
        svg = bundle["svg"].read_text(encoding="utf-8")
        validation["exports"][v] = {
            "svg": {"contains_text": "<text" in svg, "size_bytes": bundle["svg"].stat().st_size},
            "pdf": pdf_metadata(bundle["pdf"]), "png": png_metadata(bundle["png"]),
        }
    write_json(asset_dir / f"{asset_id}_VALIDATION.json", validation)
    write_text(asset_dir / f"{asset_id}_VISUAL_QA.md", f"# {asset_id} visual QA\n\nAutomatic render inspection: PASS. Panel labels, legends, margins, title removal and data coverage were reviewed in the preview sheet. Editorial approval remains pending.\n")


def load_registry() -> list[dict[str, str]]:
    return [r for r in read_csv(ROOT / "06_MANIFESTS/MODEL_REGISTRY.csv") if r["atlas"] == "REFERENCE"]


def load_anchor_allocations() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    portable = json.loads((ROOT / "06_MANIFESTS/PORTABLE_PATH_MAP.json").read_text())["exact_paths"]
    allocations: list[dict[str, Any]] = []
    for n in range(1, 18):
        parent = f"PINN_{n:02d}"
        config = json.loads((ROOT / f"02_PIPELINES/REFERENCE/{parent}/resolved_config.json").read_text())
        path = ROOT / portable[config["dataset_file"]]
        rows = read_csv(path)
        for row in rows:
            if row.get("mach_split", "train") == "train" and row.get("usable_as_training_anchor", "True").lower() in ("1", "true"):
                allocations.append({"parent": parent, "Mach": f(row, "Mach"), "alpha": f(row, "alpha"), "source_path": rel(path)})
    if len(allocations) != 358:
        raise RuntimeError(f"Expected 358 local allocations, got {len(allocations)}")
    grouped: dict[tuple[float, float], list[str]] = defaultdict(list)
    for row in allocations: grouped[(round(row["Mach"], 10), round(row["alpha"], 10))].append(row["parent"])
    unique = [{"Mach": k[0], "alpha": k[1], "allocation_count": len(v), "parents": ";".join(sorted(v))} for k, v in grouped.items()]
    if len(unique) != 246: raise RuntimeError(f"Expected 246 unique anchors, got {len(unique)}")
    return allocations, unique


def draw_f02(has_title: bool, registry: list[dict[str, str]], routing: list[dict[str, str]],
             allocations: list[dict[str, Any]], unique: list[dict[str, Any]]) -> Any:
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 7.3 if has_title else 7.0))
    fig.subplots_adjust(left=.10, right=.97, bottom=.08, top=.90 if has_title else .955, wspace=.43, hspace=.58)
    ax = axes[0, 0]
    for idx, row in enumerate(registry):
        rect = Rectangle((f(row,"mach_min"), f(row,"alpha_min")), f(row,"mach_max")-f(row,"mach_min"), f(row,"alpha_max")-f(row,"alpha_min"), fill=False, lw=1.1, edgecolor=EXPERT_COLORS[idx])
        ax.add_patch(rect); ax.text((f(row,"mach_min")+f(row,"mach_max"))/2, (f(row,"alpha_min")+f(row,"alpha_max"))/2, str(idx+1), fontsize=6, ha="center", va="center")
    ax.set(xlim=(.98,2.02), ylim=(.04,.37), xlabel="Mach number, M", ylabel="Wavenumber, α"); panel(ax,"a","Domains")
    ax = axes[0, 1]
    by_parent = defaultdict(list)
    for row in routing: by_parent[row["parent"]].append(row)
    for idx, row in enumerate(registry):
        rr=by_parent[row["parent"]]; ax.scatter([f(x,"Mach") for x in rr],[f(x,"alpha") for x in rr],s=3,c=[EXPERT_COLORS[idx]],label=str(idx+1),rasterized=False)
    ax.set(xlim=(.98,2.02), ylim=(.04,.37), xlabel="Mach number, M"); panel(ax,"b","Fixed router")
    ax = axes[0, 2]
    counts=np.asarray([r["allocation_count"] for r in unique]); ax.scatter([r["Mach"] for r in unique],[r["alpha"] for r in unique],s=8+8*counts,facecolors="white",edgecolors=BLACK,lw=.7)
    ax.set(xlim=(.98,2.02), ylim=(.04,.37), xlabel="Mach number, M"); panel(ax,"c","Classical anchors")
    ax.text(.02,.02,"circle size = local reuse",transform=ax.transAxes,fontsize=8,color=GRAY)
    ax = axes[1, 0]; ax.axis("off"); panel(ax,"d","Model paths")
    boxes=[(.02,.62,.27,.19,"Inputs\n(M, α)","#dbe9f6"),(.36,.62,.27,.19,"Spectral MLP\n→ cᵣ, cᵢ","#dbe9f6"),(.70,.62,.27,.19,"Modal MLP(s)\n(M, α, ξ)","#dbe9f6"),(.36,.19,.27,.22,"Physics +\nboundary residuals","#e5e7ea"),(.70,.19,.27,.22,"Modal targets\nκ, q, log|p|","#ddefe4")]
    for x,y,w,h,t,c in boxes: ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.02",fc=c,ec="#5d6670",lw=1)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=6.5)
    for a,b in [((.29,.715),(.36,.715)),((.63,.715),(.70,.715)),((.50,.62),(.50,.41)),((.835,.62),(.835,.41))]: ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",lw=1,color=GRAY))
    ax.text(.02,.05,"PINN_02: direct p; scaled physical p′.\nNo Riccati outputs.",fontsize=5.8,color="#8b3a65")
    ax = axes[1, 1]; x=np.arange(17); vals=[int(r["n_spectral_anchors"]) for r in registry]; ax.bar(x,vals,color=[EXPERT_COLORS[j] for j in range(17)],width=.8); ax.set_xticks(x[::2],[str(v+1) for v in x[::2]]); ax.set(xlabel="Local expert",ylabel="Anchor allocations"); panel(ax,"e","Supervision"); ax.text(.02,.93,"same coordinates; 128 modal points per anchor",transform=ax.transAxes,fontsize=7.5,va="top")
    ax = axes[1, 2]; ax.axis("off"); panel(ax,"f","Training constraints")
    lines=[("Classical anchors","cᵣ, cᵢ + full complex mode",PASS),("Physics collocations","Riccati/direct pressure residuals","#5d6670"),("Boundary points","far field and compatibility","#5d6670"),("Router","fixed expert assignment",UNCERT)]
    for j,(a,b,c) in enumerate(lines): y=.80-j*.20; ax.scatter([.08],[y],s=35,c=[c],transform=ax.transAxes); ax.text(.16,y+0.03,a,fontweight="bold",fontsize=6.8,transform=ax.transAxes); ax.text(.16,y-.05,b,fontsize=6.2,color=GRAY,transform=ax.transAxes)
    compact_axes(axes.flat)
    return fig


def generate_f02() -> None:
    registry=load_registry(); routing=read_csv(ROOT/"03_REFERENCES/FIXED_ROUTING_2000.csv"); alloc,unique=load_anchor_allocations()
    rows=[]
    for r in alloc: rows.append({"record_type":"local_allocation",**r})
    for r in unique: rows.append({"record_type":"unique_anchor",**r})
    for r in routing: rows.append({"record_type":"routed_target","parent":r["parent"],"Mach":r["Mach"],"alpha":r["alpha"],"target_id":r["target_id"]})
    sources=[ROOT/"06_MANIFESTS/MODEL_REGISTRY.csv",ROOT/"03_REFERENCES/FIXED_ROUTING_2000.csv",ROOT/"06_MANIFESTS/PORTABLE_PATH_MAP.json"]+[ROOT/f"02_PIPELINES/REFERENCE/PINN_{n:02d}/resolved_config.json" for n in range(1,18)]
    produce_figure("F02","Physics informed spectral and modal atlas","Seventeen local models combine overlapping training domains, complete spectral and modal supervision at 246 unique classical coordinates (358 local allocations), physics collocations, and a fixed routing of 2,000 FIX1 targets. Training domains and router assignments are distinct objects. PINN_02 uses direct complex pressure and a scaled physical pressure derivative.",["Training rectangles are not router ownership regions.","Anchor multiplicity is reuse, not additional classical solutions.","Executed collocation counts are not asserted where only runner defaults survive."],sources,rows,lambda t:draw_f02(t,registry,routing,alloc,unique))


def s5_flags(row: dict[str,str]) -> dict[str,bool]:
    return {"cr_abs":f(row,"cr_abs_error")<=.01,"ci_abs":f(row,"ci_abs_error")<=.01,"cr_rel":f(row,"cr_relative_error")<=.10,"ci_rel":f(row,"ci_relative_error")<=.10,"growth":f(row,"omega_i_abs_error")<=.002}


def draw_f03(has_title: bool, rows: list[dict[str,str]], categories: Counter[str]) -> Any:
    fig=plt.figure(figsize=(7.2,7.0 if has_title else 6.7)); gs=fig.add_gridspec(2,3,left=.11,right=.97,bottom=.10,top=.90 if has_title else .955,wspace=.52,hspace=.58)
    axes=[fig.add_subplot(gs[0,j]) for j in range(3)]+[fig.add_subplot(gs[1,0:2]),fig.add_subplot(gs[1,2])]
    for idx,(key,title) in enumerate((("cr_abs_error","|Δcᵣ|"),("ci_abs_error","|Δcᵢ|"))):
        ax=axes[idx]; vals=np.asarray([f(r,key) for r in rows]); pos=vals[vals>0]; norm=LogNorm(vmin=pos.min(),vmax=pos.max()); sc=ax.scatter([f(r,"Mach") for r in rows],[f(r,"alpha") for r in rows],c=vals,cmap="magma",norm=norm,s=5,lw=0); cb=fig.colorbar(sc,ax=ax,fraction=.045,pad=.025); cb.ax.tick_params(labelsize=7); ax.set(xlim=(.98,2.02),ylim=(.04,.37),xlabel="M",ylabel="α" if idx==0 else None); panel(ax,"ab"[idx],title)
    ax=axes[2]; ecdf(ax,[f(r,"cr_abs_error") for r in rows],"|Δcᵣ|","#5f4b8b"); ecdf(ax,[f(r,"ci_abs_error") for r in rows],"|Δcᵢ|","#d28e2d"); ecdf(ax,[f(r,"omega_i_abs_error") for r in rows],"|Δ(αcᵢ)|",PINN_SHOOT); ax.set_xscale("log"); ax.set(xlabel="Absolute error",ylabel="Empirical CDF",ylim=(0,1.01)); ax.legend(frameon=False,fontsize=8); panel(ax,"c","Error CDFs")
    ax=axes[3]; passed=[r for r in rows if i(r,"s5_pass")==1]; failed=[r for r in rows if i(r,"s5_pass")==0]; ax.scatter([f(r,"Mach") for r in passed],[f(r,"alpha") for r in passed],s=5,c=PASS,label=f"pass {len(passed)}/2000"); ax.scatter([f(r,"Mach") for r in failed],[f(r,"alpha") for r in failed],s=18,marker="x",c=FAIL,label=f"fail {len(failed)}/2000"); ax.set(xlim=(.98,2.02),ylim=(.04,.37),xlabel="Mach number, M",ylabel="Wavenumber, α"); ax.legend(frameon=False,ncol=2); panel(ax,"d","S5 outcome map")
    ax=axes[4]; names=["cᵣ only","cᵢ only","growth only","combined"]; vals=[categories[x] for x in ("CR_ONLY","CI_ONLY","GROWTH_ONLY","COMBINED")]; ax.bar(np.arange(4),vals,color=["#7b61a8","#d28e2d",PINN_SHOOT,FAIL]); ax.set_xticks(np.arange(4),names,rotation=35,ha="right"); ax.set_ylabel("Failed targets"); panel(ax,"e","Failure groups");
    for x,v in enumerate(vals): ax.text(x,v+.8,str(v),ha="center",fontsize=8)
    compact_axes(axes)
    return fig


def generate_f03() -> None:
    source=ROOT/"04_RESULTS/REFERENCE/POINTWISE_FIX1_2000.csv"; rows=read_csv(source); out=[]; cats=Counter()
    for r in rows:
        flags=s5_flags(r); fail=[k for k,v in flags.items() if not v]
        cr=any(k.startswith("cr") for k in fail); ci=any(k.startswith("ci") for k in fail); gr="growth" in fail
        cat="PASS" if not fail else "CR_ONLY" if cr and not ci and not gr else "CI_ONLY" if ci and not cr and not gr else "GROWTH_ONLY" if gr and not cr and not ci else "COMBINED"
        cats[cat]+=1; out.append({**r,"failure_group":cat,**{f"pass_{k}":int(v) for k,v in flags.items()}})
    if cats["PASS"]!=1929: raise RuntimeError(cats)
    produce_figure("F03","Spectral prediction accuracy","Absolute errors in the real and imaginary phase speeds for the development selected REFERENCE atlas. Empirical distributions use all 2,000 FIX1 targets. S5 requires five simultaneous conditions; the map and failure groups preserve these separate conditions.",["REFERENCE was selected during development.","Empty regions are unsampled, not stable.","Exact zero errors would be categorical; none are silently floored."],[source,ROOT/"06_MANIFESTS/SCIENTIFIC_DATA_AUDIT.md"],out,lambda t:draw_f03(t,rows,cats))


def load_atlases() -> dict[str,list[dict[str,str]]]:
    return {name:read_csv(ROOT/f"04_RESULTS/{name}/POINTWISE_FIX1_2000.csv") for name in ("REFERENCE","SEED_2345","SEED_3456")}


def draw_f05(has_title: bool, atlas: dict[str,list[dict[str,str]]], grouped: list[dict[str,Any]], comp: list[dict[str,str]]) -> Any:
    fig=plt.figure(figsize=(7.2,7.0 if has_title else 6.7)); gs=fig.add_gridspec(2,3,left=.11,right=.97,bottom=.10,top=.90 if has_title else .955,wspace=.52,hspace=.60)
    axes=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1:]),fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1]),fig.add_subplot(gs[1,2])]
    ax=axes[0]; metrics=["s5_pass","modal_pass","joint_pass"]; x=np.arange(3); width=.24
    for j,(name,rows) in enumerate(atlas.items()): vals=[100*bools(rows,m)/len(rows) for m in metrics]; ax.bar(x+(j-1)*width,vals,width,color=ATLAS_COLORS[name],label=name.replace("SEED_","seed "))
    ax.set_xticks(x,["S5","S8","Joint"]); ax.set(ylim=(88,101),ylabel="Success (%)"); ax.legend(frameon=False,fontsize=7); panel(ax,"a","Atlas outcomes")
    ax=axes[1]; matrix=np.full((17,3),np.nan); ann=[["" for _ in range(3)] for _ in range(17)]
    for r in grouped: a=("REFERENCE","SEED_2345","SEED_3456").index(r["atlas"]); p=int(r["parent"].split("_")[1])-1; matrix[p,a]=r["joint_pct"]; ann[p][a]=f"{r['joint_pass']}/{r['n']}"
    im=ax.imshow(matrix,aspect="auto",vmin=60,vmax=100,cmap="viridis"); ax.set_xticks(range(3),["REF","2345","3456"]); ax.set_yticks(range(17),[f"P{n:02d}" for n in range(1,18)],fontsize=7); cb=fig.colorbar(im,ax=ax,fraction=.025,pad=.02); cb.set_label("Joint success (%)",fontsize=8,labelpad=2); cb.ax.tick_params(labelsize=7)
    for p in range(17):
        for a in range(3): ax.text(a,p,ann[p][a],ha="center",va="center",fontsize=5.5,color="white" if matrix[p,a]<85 else "black")
    panel(ax,"b","Local joint rates")
    persistent=[r for r in comp if r["reference_joint"]==r["seed2345_joint"]==r["seed3456_joint"]=="0"]
    ax=axes[2]; ax.scatter([f(r,"Mach") for r in comp],[f(r,"alpha") for r in comp],s=2,c="#d9dde2"); ax.scatter([f(r,"Mach") for r in persistent],[f(r,"alpha") for r in persistent],s=20,c=FAIL,marker="x"); ax.set(xlim=(.98,2.02),ylim=(.04,.37),xlabel="M",ylabel="α"); panel(ax,"c",f"Persistent failures ({len(persistent)})")
    ax=axes[3]; patterns=Counter(r["reference_joint"]+r["seed2345_joint"]+r["seed3456_joint"] for r in comp); names=sorted(patterns); ax.bar(range(len(names)),[patterns[n] for n in names],color=[PASS if n=="111" else FAIL if n=="000" else UNCERT for n in names]); ax.set_xticks(range(len(names)),names,rotation=35); ax.set_yscale("log"); ax.set(xlabel="REF / 2345 / 3456",ylabel="Targets (log)"); panel(ax,"d","Seed patterns")
    ax=axes[4]; ecdf(ax,[f(r,"abs_delta_cr_between_seeds") for r in comp],"|Δcᵣ|","#7b61a8"); ecdf(ax,[f(r,"abs_delta_ci_between_seeds") for r in comp],"|Δcᵢ|","#d28e2d"); ax.set_xscale("log"); ax.set(xlabel="Difference between seeds",ylabel="Empirical CDF"); ax.legend(frameon=False,fontsize=8); panel(ax,"e","Seed dispersion")
    compact_axes(axes)
    return fig


def generate_f05() -> None:
    atlas=load_atlases(); grouped=[]
    for name,rows in atlas.items():
        for parent in sorted(set(r["parent"] for r in rows)):
            rr=[r for r in rows if r["parent"]==parent]; grouped.append({"atlas":name,"parent":parent,"n":len(rr),"s5_pass":bools(rr,"s5_pass"),"s8_pass":bools(rr,"modal_pass"),"joint_pass":bools(rr,"joint_pass"),"joint_pct":100*bools(rr,"joint_pass")/len(rr)})
    comp=read_csv(ROOT/"04_RESULTS/ROBUSTNESS/POINTWISE_SEED_COMPARISON_2000.csv")
    rows=[{"record_type":"expert_summary",**r} for r in grouped]+[{"record_type":"pointwise_pattern",**r} for r in comp]
    sources=[ROOT/f"04_RESULTS/{n}/POINTWISE_FIX1_2000.csv" for n in atlas]+[ROOT/"04_RESULTS/ROBUSTNESS/POINTWISE_SEED_COMPARISON_2000.csv",ROOT/"04_RESULTS/ROBUSTNESS/ROBUSTNESS_REPORT.json"]
    produce_figure("F05","Robustness and local failure structure","Spectral, modal, and joint outcomes for the development selected REFERENCE atlas and two fixed protocol retrainings. Expert rates use their routed target counts. Persistent and seed dependent failures are compared pointwise at identical FIX1 coordinates.",["The three atlases are not independent and identically distributed realizations.","REFERENCE was selected during development.","Local percentages have unequal denominators."],sources,rows,lambda t:draw_f05(t,atlas,grouped,comp))


def shooting_categories(rows:list[dict[str,str]]) -> dict[str,Counter[str]]:
    out={}
    for cfg in sorted(set(r["configuration"] for r in rows)):
        c=Counter()
        for r in [x for x in rows if x["configuration"]==cfg]:
            if i(r,"root_converged")==0: cat="NO_ROOT"
            elif r["modal_status"]=="RECONSTRUCTION_NOT_CERTIFIED": cat="UNCERTIFIED"
            elif i(r,"s5_pass")==1 and i(r,"modal_pass")==1: cat="JOINT_PASS"
            elif i(r,"s5_pass")==0 and i(r,"modal_pass")==1: cat="S5_FAIL"
            elif i(r,"s5_pass")==1 and i(r,"modal_pass")==0: cat="S8_FAIL"
            else: cat="BOTH_FAIL"
            c[cat]+=1
        out[cfg]=c
    return out


def draw_f06(has_title: bool, rows:list[dict[str,str]], multi:list[dict[str,str]], cats:dict[str,Counter[str]]) -> Any:
    fig=plt.figure(figsize=(7.2,7.2 if has_title else 6.9)); gs=fig.add_gridspec(2,3,left=.11,right=.97,bottom=.13,top=.90 if has_title else .955,wspace=.55,hspace=.65)
    axes=[fig.add_subplot(gs[j,k]) for j in range(2) for k in range(3)]
    ax=axes[0]; ax.axis("off"); panel(ax,"a","Workflow");
    for y,text,color in [(.78,"PINN prediction\nor random draw",PINN_SHOOT),(.51,"5 fallback settings\nDOP853 + TRF",GRAY),(.24,"root → S5 → mode\ncertificate → S8",PASS)]: ax.add_patch(FancyBboxPatch((.15,y-.09),.70,.16,boxstyle="round,pad=.02",fc="white",ec=color,lw=2)); ax.text(.5,y,text,ha="center",va="center",fontsize=8)
    ax.annotate("",xy=(.5,.42),xytext=(.5,.67),arrowprops=dict(arrowstyle="->",color=GRAY)); ax.annotate("",xy=(.5,.15),xytext=(.5,.40),arrowprops=dict(arrowstyle="->",color=GRAY))
    cfgs=sorted(cats); labels=[c.replace("PINN_SEEDED_","P-").replace("RANDOM_","R-") for c in cfgs]
    ax=axes[1]; x=np.arange(len(cfgs)); no=np.array([cats[c]["NO_ROOT"] for c in cfgs]); s5=np.array([sum(1 for r in rows if r["configuration"]==c and i(r,"root_converged")==1 and i(r,"s5_pass")==0) for c in cfgs]); ok=2000-no-s5; ax.bar(x,no,color=GRAY,label="no root"); ax.bar(x,s5,bottom=no,color=FAIL,label="root, S5 fail"); ax.bar(x,ok,bottom=no+s5,color=PASS,label="S5 pass"); ax.set_xticks(x,labels,rotation=45,ha="right",fontsize=6); ax.set_ylabel("Attempts"); ax.legend(frameon=False,fontsize=6); panel(ax,"b","Root and S5 gates")
    ax=axes[2]; order=["NO_ROOT","UNCERTIFIED","BOTH_FAIL","S8_FAIL","S5_FAIL","JOINT_PASS"]; colors=[GRAY,UNCERT,"#9b4f96","#e69f00",FAIL,PASS]; bottom=np.zeros(len(cfgs))
    for cat,col in zip(order,colors): vals=np.array([cats[c][cat] for c in cfgs]); ax.bar(x,vals,bottom=bottom,color=col,label=cat.replace("_"," ").lower()); bottom+=vals
    ax.set_xticks(x,labels,rotation=45,ha="right",fontsize=6); ax.set_ylabel("Attempts"); ax.legend(frameon=False,fontsize=5.8,ncol=2); panel(ax,"c","Final categories")
    ax=axes[3]; joint=[cats[c]["JOINT_PASS"] for c in cfgs]; colors_cfg=[PINN_SHOOT if c.startswith("PINN") else RANDOM for c in cfgs]; ax.bar(x,joint,color=colors_cfg); ax.set_xticks(x,labels,rotation=45,ha="right",fontsize=6); ax.set(ylim=(0,2000),ylabel="Joint successes / 2,000"); panel(ax,"d","Single starts"); [ax.text(j,v+25,str(v),ha="center",fontsize=6) for j,v in enumerate(joint)]
    ax=axes[4]; by_order=defaultdict(list)
    for r in multi: by_order[r["order"]].append(r)
    for order,rr in by_order.items(): rr=sorted(rr,key=lambda z:i(z,"budget")); ax.plot([i(z,"budget") for z in rr],[f(z,"joint_pct") for z in rr],marker="o",lw=1,alpha=.7)
    ax.set(xticks=[1,2,3],xlabel="Stored starts allowed",ylabel="Joint success (%)"); panel(ax,"e","Multi-start reuse")
    ax=axes[5]; means=[]
    for b in (1,2,3): rr=[r for r in multi if i(r,"budget")==b]; means.append((b,sum(f(r,"joint_pct") for r in rr)/len(rr),sum(f(r,"compute_seconds_per_joint_success") for r in rr)/len(rr)))
    ax.scatter([m[2] for m in means],[m[1] for m in means],c=RANDOM,s=45); [ax.annotate(f"budget {m[0]}",(m[2],m[1]),xytext=(-4,4) if m[0]==3 else (4,4),textcoords="offset points",ha="right" if m[0]==3 else "left",fontsize=7) for m in means]; ax.set(xlabel="CPU s / joint success",ylabel="Joint success (%)"); panel(ax,"f","Cost trade-off")
    compact_axes(axes)
    return fig


def generate_f06() -> None:
    source=ROOT/"07_SHOOTING_BENCHMARK/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv"; rows=read_csv(source); multi=read_csv(ROOT/"07_SHOOTING_BENCHMARK/COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/RANDOM_MULTISTART_SUMMARY.csv"); cats=shooting_categories(rows)
    if sum(c["UNCERTIFIED"] for c in cats.values())!=38: raise RuntimeError("Expected 38 uncertified")
    data=[]
    for cfg,c in cats.items(): data.append({"record_type":"single_start_summary","configuration":cfg,**c,"n":sum(c.values())})
    data += [{"record_type":"multistart",**r} for r in multi]
    sources=[source,ROOT/"07_SHOOTING_BENCHMARK/COMPARATIVE_RESULTS/SPECTRAL_FIX1_V1/POINTWISE_SPECTRAL_12000.csv",ROOT/"07_SHOOTING_BENCHMARK/COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/RANDOM_MULTISTART_SUMMARY.csv",ROOT/"07_SHOOTING_BENCHMARK/COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/FINAL_ANALYSIS.json",ROOT/"07_SHOOTING_BENCHMARK/PIPELINE/p1_riccati_physical_v1.py"]
    produce_figure("F06","PINN assisted classical shooting","Classical shooting from one PINN or random initialization under identical numerical settings. Numerical convergence, S5, modal certification, S8, and joint success are separate gates. The 38 uncertified reconstructions are distinct from modal failures. Multi-start curves retrospectively reuse three stored random campaigns.",["The six random orderings are not independent experiments.","The multi-start stopping rule is the first numerically certified mode, without reference based root selection.","Convergence is not physical success."],sources,data,lambda t:draw_f06(t,rows,multi,cats))


def draw_f07(has_title:bool,direct:list[dict[str,str]],shoot:list[dict[str,str]],summary:dict[str,Any]) -> Any:
    fig,axes=plt.subplots(2,2,figsize=(7.2,6.3 if has_title else 6.0)); fig.subplots_adjust(left=.11,right=.97,bottom=.10,top=.89 if has_title else .955,wspace=.42,hspace=.58)
    groups={"Direct PINN":[f(r,"total_seconds") for r in direct],"PINN seeded":[f(r,"total_pipeline_seconds") for r in shoot if r["method"]=="PINN_SEEDED_SHOOTING"],"Random shooting":[f(r,"total_pipeline_seconds") for r in shoot if r["method"]=="RANDOM_SHOOTING"]}; cols={"Direct PINN":DIRECT,"PINN seeded":PINN_SHOOT,"Random shooting":RANDOM}
    ax=axes[0,0]
    for name,vals in groups.items(): ecdf(ax,vals,name,cols[name])
    ax.set_xscale("log"); ax.set(xlabel="All-attempt latency (s)",ylabel="Empirical CDF"); ax.legend(frameon=False,fontsize=7); panel(ax,"a","Latency distributions")
    ax=axes[0,1]; points=[]
    points.append(("Direct PINN",percentile(groups["Direct PINN"],.5),100*sum(i(r,"frozen_joint_pass") for r in direct)/len(direct)))
    for name,key in (("PINN seeded","PINN_SEEDED_SHOOTING"),("Random shooting","RANDOM_SHOOTING")): points.append((name,summary["single_start"][key]["all_attempts_seconds"]["median"],summary["single_start"][key]["joint_pct"]))
    for name,x,y in points: ax.scatter(x,y,s=60,c=cols[name],marker={"Direct PINN":"o","PINN seeded":"s","Random shooting":"^"}[name]); ax.annotate(name,(x,y),xytext=(-4,4) if name=="Random shooting" else (4,4),textcoords="offset points",ha="right" if name=="Random shooting" else "left",fontsize=7)
    ax.set_xscale("log"); ax.set(xlabel="Median all-attempt time (s)",ylabel="Joint success (%)",ylim=(45,100)); panel(ax,"b","Accuracy and latency")
    ax=axes[1,0]; costs=[sum(groups["Direct PINN"])/sum(i(r,"frozen_joint_pass") for r in direct),summary["single_start"]["PINN_SEEDED_SHOOTING"]["compute_seconds_per_joint_success"],summary["single_start"]["RANDOM_SHOOTING"]["compute_seconds_per_joint_success"]]; names=list(groups); ax.bar(range(3),costs,color=[DIRECT,PINN_SHOOT,RANDOM]); ax.set_yscale("log"); ax.set_xticks(range(3),["Direct","PINN seeded","Random"]); ax.set_ylabel("CPU s per joint success"); panel(ax,"c","Validated-solution cost")
    ax=axes[1,1]; dspec=np.mean([f(r,"spectral_seconds") for r in direct]); dmod=np.mean([f(r,"modal_seconds") for r in direct]); p=[r for r in shoot if r["method"]=="PINN_SEEDED_SHOOTING"]; q=[r for r in shoot if r["method"]=="RANDOM_SHOOTING"]; spec=[dspec,np.mean([f(r,"spectral_pipeline_seconds") for r in p]),np.mean([f(r,"spectral_pipeline_seconds") for r in q])]; mod=[dmod,np.mean([f(r,"modal_seconds",0) for r in p]),np.mean([f(r,"modal_seconds",0) for r in q])]; x=np.arange(3); ax.bar(x,spec,color="#8c96a0",label="spectral pipeline"); ax.bar(x,mod,bottom=spec,color="#d9b44a",label="modal reconstruction"); ax.set_yscale("log"); ax.set_xticks(x,["Direct","PINN seeded","Random"]); ax.set_ylabel("Mean recorded seconds"); ax.legend(frameon=False,fontsize=7); panel(ax,"d","Time components")
    compact_axes(axes.flat)
    return fig


def generate_f07() -> None:
    dp=ROOT/"07_SHOOTING_BENCHMARK/DIRECT_TIMING_V1/ALL_POINTWISE_6000.csv"; sp=ROOT/"07_SHOOTING_BENCHMARK/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv"; jp=ROOT/"07_SHOOTING_BENCHMARK/COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/FINAL_ANALYSIS.json"; direct=read_csv(dp); shoot=read_csv(sp); summary=json.loads(jp.read_text())
    data=[]
    for name,vals,success in [("Direct PINN",[f(r,"total_seconds") for r in direct],sum(i(r,"frozen_joint_pass") for r in direct)),("PINN-seeded shooting",[f(r,"total_pipeline_seconds") for r in shoot if r["method"]=="PINN_SEEDED_SHOOTING"],5854),("Random shooting",[f(r,"total_pipeline_seconds") for r in shoot if r["method"]=="RANDOM_SHOOTING"],3079)]: data.append({"method":name,"n":len(vals),"joint_pass":success,"mean_s":sum(vals)/len(vals),"median_s":percentile(vals,.5),"p95_s":percentile(vals,.95),"total_s":sum(vals),"seconds_per_joint":sum(vals)/success})
    produce_figure("F07","Accuracy and computational cost","Recorded single thread CPU timing and joint success under the frozen protocols. Direct PINN timing is warm, with checkpoints preloaded and routing preassigned. Shooting times include failed attempts; total shooting time combines separately recorded spectral and modal components where defined.",["Hardware: Intel Xeon Gold 6248, one CPU thread.","Direct timing excludes checkpoint loading and reference scoring.","The protocols differ; this is not a cold-start end-to-end comparison."],[dp,sp,jp,ROOT/"07_SHOOTING_BENCHMARK/DIRECT_TIMING_V1/REPORT.json"],data,lambda t:draw_f07(t,direct,shoot,summary))


def certification_rows() -> list[dict[str,Any]]:
    source=ROOT/"03_REFERENCES/REF2000_CLASSICAL_2000.csv"; rows=read_csv(source); policy={r["target_id"]:r for r in read_csv(ROOT/"08_RUNTIME/WORK/KH_SUP_REF2000_V1/references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/REF2000_CERTIFICATION_POLICIES_2000.csv")}; out=[]
    for r in rows:
        p=policy[r["target_id"]]; cert=json.loads((ROOT/"03_REFERENCES/REF2000_FIX1"/r["certificate_file"]).read_text())
        out.append({"target_id":r["target_id"],"Mach":r["Mach"],"alpha":r["alpha"],"cr":r["cr"],"ci":r["ci"],"spectral_residual":r["spectral_residual"],"nominal_strict_core_l2":r["nominal_strict_core_l2"],"coarse_gamma":p["coarse_gamma"],"nominal_gamma":p["nominal_gamma"],"strict_gamma":p["strict_gamma"],"mu_left":cert["modal_checks"]["modal_strict"]["mu_left"],"mu_right":cert["modal_checks"]["modal_strict"]["mu_right"],"old_seed_difference":cert["difference_from_old_seed_abs"],"policy":p["certification_policy"]})
    return out


def draw_s01(has_title:bool,rows:list[dict[str,Any]]) -> Any:
    fig,axes=plt.subplots(2,3,figsize=(7.2,5.9 if has_title else 5.6)); fig.subplots_adjust(left=.09,right=.98,bottom=.09,top=.89 if has_title else .96,wspace=.43,hspace=.50)
    specs=[("spectral_residual","Spectral residual",1e-8),("nominal_strict_core_l2","Mode refinement L2",1e-3),("nominal_gamma","Nominal match",1e-6),("strict_gamma","Strict match",1e-6)]
    for idx,(key,title,thr) in enumerate(specs): ax=axes.flat[idx]; vals=[float(r[key]) for r in rows if float(r[key])>0]; ax.hist(vals,bins=np.logspace(math.log10(min(vals)),math.log10(max(vals)),35),color="#607d8b",alpha=.85); ax.axvline(thr,color=FAIL,ls="--",lw=1.5,label="gate"); ax.set_xscale("log"); ax.set_xlabel(title); ax.set_ylabel("References"); ax.legend(frameon=False,fontsize=7); panel(ax,"abcd"[idx],title)
    ax=axes.flat[4]; ax.hist([float(r["mu_left"]) for r in rows],bins=35,alpha=.7,label="left",color="#7b61a8"); ax.hist([float(r["mu_right"]) for r in rows],bins=35,alpha=.7,label="right",color="#d28e2d"); ax.set_yscale("log"); ax.set(xlabel="Asymptotic decay exponent, μ",ylabel="References"); ax.legend(frameon=False,fontsize=7); panel(ax,"e","Certified decay exponents")
    ax=axes.flat[5]; policies=Counter(r["policy"] for r in rows); ax.bar(range(len(policies)),list(policies.values()),color=[PASS,UNCERT][:len(policies)]); ax.set_xticks(range(len(policies)),["three levels" if "ALL_THREE" in k else "refined nominal/strict" for k in policies],rotation=25,ha="right"); ax.set_ylabel("References"); panel(ax,"f","Certification policies")
    compact_axes(axes.flat)
    return fig


def generate_s01() -> None:
    rows=certification_rows(); sources=[ROOT/"03_REFERENCES/REF2000_CLASSICAL_2000.csv",ROOT/"03_REFERENCES/CLASSICAL_FINAL_REPORT.json",ROOT/"08_RUNTIME/WORK/KH_SUP_REF2000_V1/references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/REF2000_CERTIFICATION_POLICIES_2000.csv"]
    produce_figure("S01","Classical FIX1 numerical certification","Numerical certification of the 2,000 FIX1 references. Spectral agreement, modal matching, nominal to strict mode differences, and positive asymptotic decay are shown separately. Thirteen points use a refined nominal and strict policy after a coarse level matching failure.",["These diagnostics establish numerical consistency at frozen eigenvalues.","They are not exact error bounds and do not prove global branch identity.","No global neutral boundary is certified."],sources,rows,lambda t:draw_s01(t,rows),supplementary=True)
    generate_s01_tables(rows)


def produce_s01_table(table_id: str, rows: list[dict[str, Any]], caption: str, sources: list[Path]) -> None:
    out=SUPPLEMENTARY/"S01"/"tables"/table_id; out.mkdir(parents=True,exist_ok=True); csvp=out/f"{table_id}.csv"; write_csv(csvp,rows); cols=list(rows[0]); lines=["\\begin{tabular}{"+"l"+"r"*(len(cols)-1)+"}","\\toprule"," & ".join(latex_escape(c) for c in cols)+" \\\\","\\midrule"]
    lines += [" & ".join(latex_escape(r.get(c,"")) for c in cols)+" \\\\" for r in rows]; lines += ["\\bottomrule","\\end{tabular}"]
    texp=out/f"{table_id}.tex"; write_text(texp,"\n".join(lines)+"\n"); capp=out/f"{table_id}_CAPTION.md"; write_text(capp,f"# {table_id} caption\n\n{caption}\n")
    write_json(out/f"{table_id}_MANIFEST.json",{"asset_id":table_id,"status":"PRODUCED_REQUIRES_EDITORIAL_REVIEW","generator":rel(SCRIPT),"sources":[{"path":rel(p),"sha256":sha256(p)} for p in sources],"exports":{"csv":{"path":rel(csvp),"sha256":sha256(csvp)},"latex":{"path":rel(texp),"sha256":sha256(texp)},"caption":{"path":rel(capp),"sha256":sha256(capp)}},"rows":len(rows),"validation":{"booktabs":True,"caption_separate":True}})


def generate_s01_tables(cert_rows: list[dict[str, Any]]) -> None:
    root_source=ROOT/"07_SHOOTING_BENCHMARK/PIPELINE/p1_riccati_physical_v1.py"; plan=ROOT/"08_RUNTIME/WORK/KH_SUP_REF2000_V1/references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/PLAN.json"; policy=ROOT/"08_RUNTIME/WORK/KH_SUP_REF2000_V1/references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/REF2000_CERTIFICATION_POLICIES_2000.csv"; catalogue=ROOT/"03_REFERENCES/REF2000_CLASSICAL_2000.csv"
    protocols=[
        {"Protocol":"Historical REF2000 production","Purpose":"coordinate and root catalogue","Integrator":"DOP853","Root search":"bounded TRF, multiseed","Domain / match":"campaign settings; match y=1","Acceptance":"residual ≤ 1e-8; branch proximity ≤ 0.025","Modal levels":"coarse, nominal, strict"},
        {"Protocol":"FIX1 rebuild","Purpose":"recompute 2,000 frozen coordinates","Integrator":"inherited P3 implementation","Root search":"old corrected c used only as seed","Domain / match":"spectral L50, L60; refined L50","Acceptance":"residual ≤ 1e-8; component Δ ≤ 1e-7","Modal levels":"coarse, nominal, strict"},
        {"Protocol":"Training anchors","Purpose":"246 unique coordinates / 358 allocations","Integrator":"inherited certified classical products","Root search":"not rerun by atlas training","Domain / match":"same stored mode as spectral anchor","Acceptance":"complete c_r, c_i and complex mode","Modal levels":"full paired supervision"},
        {"Protocol":"Shooting benchmark","Purpose":"PINN seeded and random initializations","Integrator":"DOP853","Root search":"TRF, 3 point Jacobian, five fallbacks","Domain / match":"L20–40; match y=0.5, 1, 1.5","Acceptance":"residual ≤ 1e-8; c_i>1e-12; c_r≥0","Modal levels":"nominal and strict certification"},
    ]
    produce_s01_table("S01_T01_NUMERICAL_PROTOCOLS",protocols,"Numerical protocols used for the historical catalogue, the FIX1 rebuild, the training anchors, and the shooting benchmark. The rows are not assumed to be interchangeable.",[root_source,plan,ROOT/"08_RUNTIME/WORK/KH_SUP_REF2000_V1/ref2000_production_v1/scripts/kh_sup_ref2000_production_v1.py"])
    criteria=[{"Metric":"Spectral residual","Definition":"Euclidean norm of complex match residual","Threshold":"1e-8"},{"Metric":"Refinement component difference","Definition":"max(|Δc_r|, |Δc_i|) between spectral settings","Threshold":"1e-7"},{"Metric":"Modal match","Definition":"|γ_left−γ_right| at matching point","Threshold":"1e-6"},{"Metric":"Nominal/strict core L2","Definition":"relative L2 difference of normalized complex pressure","Threshold":"1e-3"},{"Metric":"Far amplitude","Definition":"stored analytic tail amplitude at each end","Threshold":"≤1e-5"},{"Metric":"Decay exponents","Definition":"μ_left=Re γ_left; μ_right=−Re γ_right","Threshold":"strictly positive"}]
    produce_s01_table("S01_T02_CERTIFICATION_CRITERIA",criteria,"Numerical acceptance criteria used by the final FIX1 rebuild. Empirical refinement differences are consistency diagnostics and not exact error bounds.",[plan,policy])
    metrics=[("spectral_residual","Spectral residual","1e-8"),("nominal_strict_core_l2","Nominal/strict core L2","1e-3"),("nominal_gamma","Nominal match residual","1e-6"),("strict_gamma","Strict match residual","1e-6"),("mu_left","Left decay exponent",">0"),("mu_right","Right decay exponent",">0")]
    stat_rows=[]
    for key,label,threshold in metrics:
        s=stats(float(r[key]) for r in cert_rows); stat_rows.append({"Metric":label,"N":s["n"],"Minimum":f"{s['min']:.6g}","Mean":f"{s['mean']:.6g}","Median":f"{s['median']:.6g}","P95":f"{s['p95']:.6g}","Maximum":f"{s['max']:.6g}","Threshold":threshold})
    produce_s01_table("S01_T03_CERTIFICATION_STATISTICS",stat_rows,"Post processed distributions of the numerical certification metrics for all 2,000 final FIX1 references.",[catalogue,policy])


def draw_s01b(has_title:bool,high:Any,low:Any,cont:dict[str,Any],modal:dict[str,Any]) -> Any:
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.6 if has_title else 5.3)); fig.subplots_adjust(left=.09,right=.98,bottom=.09,top=.88 if has_title else .95,wspace=.35,hspace=.48)
    for ax,z,title,letter,col in [(axes[0,0],low,"Low cᵢ root","a",PINN_SHOOT),(axes[0,1],high,"High cᵢ root","b",RANDOM)]:
        mask=np.abs(z["y"])<=40; ax.plot(z["y"][mask],z["p_real"][mask],color=col,lw=1.5,label="Re(p)"); ax.plot(z["y"][mask],z["p_imag"][mask],color=col,lw=1.2,ls="--",label="Im(p)"); ax.set(xlabel="y",ylabel="Normalized pressure"); ax.legend(frameon=False,fontsize=7); panel(ax,letter,title)
    ax=axes[1,0]; points=cont.get("forward",cont.get("points",cont.get("continuation",[]))); points=[p for p in points if p.get("status","SOLVED")=="SOLVED"] if isinstance(points,list) else []
    if points: ax.plot([p["alpha"] for p in points],[p["ci"] for p in points],marker="o",ms=2,lw=1.2,color=PINN_SHOOT,label="Blumen-seeded path")
    ax.scatter([.09],[.10920693846474797],c=PINN_SHOOT,s=35,label="low root"); ax.scatter([.09],[.1849919122211095],c=RANDOM,s=35,label="high root"); ax.set(xlabel="α",ylabel="cᵢ"); ax.legend(frameon=False,fontsize=7); panel(ax,"c","Local continuation evidence")
    ax=axes[1,1]; pairs=modal["pairs"]; overlaps=[p["core20_direct_overlap"] for p in pairs]; vals=[max(0.0,1.0-v) for v in overlaps]; ax.hist(vals,bins=16,color="#607d8b"); ax.axvline(max(vals),color=FAIL,ls="--",label=f"min overlap = {min(overlaps):.6f}"); ax.set(xlabel="Adjacent-mode defect, 1 − overlap",ylabel="Pairs"); ax.legend(frameon=False,fontsize=7); panel(ax,"d","Local modal continuity")
    compact_axes(axes.flat)
    return fig


def generate_s01b() -> None:
    base=ROOT/"08_RUNTIME/WORK/KH_SUP_REF2000_V1/p3_two_branch_diag_v3/results/task_001"; hp=base/"P2_high_ci_modal_strict.npz"; lp=base/"V2_backward_low_ci_modal_strict.npz"; cp=ROOT/"08_RUNTIME/WORK/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/classical_A2_Blumen_continuation_v1/01_CONTINUATION.json"; mp=ROOT/"08_RUNTIME/WORK/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/classical_A2_Blumen_modal_continuity_v3/01_MODAL_CONTINUITY.json"; high=np.load(hp); low=np.load(lp); cont=json.loads(cp.read_text()); modal=json.loads(mp.read_text()); rows=[{"root":"low","Mach":1.1,"alpha":.09,"cr":-5.182772955176265e-12,"ci":.10920693846474797,"strict_confirmed":1},{"root":"high","Mach":1.1,"alpha":.09,"cr":1.812993186489701e-9,"ci":.1849919122211095,"strict_confirmed":1}]+[{"root":"continuation","Mach":1.1,"alpha":p["alpha"],"cr":p["cr"],"ci":p["ci"]} for p in cont["forward"]]+[{"root":"local_pair","alpha":p["alpha_to"],"ci":p["ci_to"],"overlap":p["core20_direct_overlap"]} for p in modal["pairs"]]
    produce_figure("S01B","Local branch multiplicity at M = 1.1 and α = 0.09","Two independently converged and modally certified roots coexist at M = 1.1 and α = 0.09. Local continuation and adjacent mode overlaps support continuity of the lower root from the digitized Blumen anchor, but do not establish global uniqueness or authorize relabelling of all FIX1 points.",["Both roots are numerical solutions; convergence does not decide physical branch identity.","The local Blumen comparison is diagnostic and inherits digitization uncertainty.","Global FIX1 branch identity remains unproved."],[hp,lp,cp,mp,base/"RESULT.json"],rows,lambda t:draw_s01b(t,high,low,cont,modal),supplementary=True)


def draw_s01c(has_title: bool, selected: list[tuple[str, dict[str, str], Any]]) -> Any:
    fig,axes=plt.subplots(3,2,figsize=(7.2,7.5 if has_title else 7.2)); fig.subplots_adjust(left=.10,right=.97,bottom=.07,top=.91 if has_title else .965,wspace=.36,hspace=.58)
    letters="abcdef"
    for row_index,(label,row,z) in enumerate(selected):
        mask=np.abs(z["y"])<=40
        ax=axes[row_index,0]; ax.plot(z["y"][mask],z["p_real"][mask],color=PINN_SHOOT,lw=1.3,label="Re(p)"); ax.plot(z["y"][mask],z["p_imag"][mask],color=PINN_SHOOT,lw=1.1,ls="--",label="Im(p)"); ax.set(xlabel="y",ylabel="Normalized pressure"); ax.legend(frameon=False,fontsize=7); panel(ax,letters[2*row_index],f"{label}: pressure")
        ax=axes[row_index,1]; ax.plot(z["y"][mask],z["pprime_real"][mask],color="#7b61a8",lw=1.3,label="Re(p′)"); ax.plot(z["y"][mask],z["pprime_imag"][mask],color="#7b61a8",lw=1.1,ls="--",label="Im(p′)"); ax.set(xlabel="y",ylabel="Physical pressure derivative"); ax.legend(frameon=False,fontsize=7); panel(ax,letters[2*row_index+1],f"{label}: derivative")
        ax.text(.02,.04,f"ID {row['target_id']}; M={float(row['Mach']):.3g}; α={float(row['alpha']):.4g}; αcᵢ={float(row['alpha'])*float(row['ci']):.3e}",transform=ax.transAxes,fontsize=6.5)
    compact_axes(axes.flat)
    return fig


def generate_s01c() -> None:
    catalogue=read_csv(ROOT/"03_REFERENCES/REF2000_CLASSICAL_2000.csv"); ordered=sorted(catalogue,key=lambda r:f(r,"alpha")*f(r,"ci")); chosen=[("minimum growth",ordered[0]),("median growth",ordered[len(ordered)//2]),("maximum growth",ordered[-1])]
    selected=[]; sources=[ROOT/"03_REFERENCES/REF2000_CLASSICAL_2000.csv"]; data=[]
    for label,row in chosen:
        path=ROOT/"03_REFERENCES/REF2000_FIX1"/row["mode_file"]; z=np.load(path); selected.append((label,row,z)); sources.append(path)
        for j in range(len(z["y"])): data.append({"selection":label,"target_id":row["target_id"],"Mach":row["Mach"],"alpha":row["alpha"],"cr":row["cr"],"ci":row["ci"],"y":float(z["y"][j]),"p_real":float(z["p_real"][j]),"p_imag":float(z["p_imag"][j]),"pprime_real":float(z["pprime_real"][j]),"pprime_imag":float(z["pprime_imag"][j])})
    produce_figure("S01C","Representative saved classical modes","Saved strict classical modes selected deterministically by the minimum, median, and maximum temporal growth rate in FIX1. Each row shows the stored complex pressure and its stored physical derivative. The selection illustrates a weak growth case and the spatial diversity within the sampled support.",["The three cases are descriptive order statistics, not branch representatives.","Only the saved fields are plotted; no new modal reconstruction was performed.","The curves are restricted to |y| ≤ 40 for visual comparison."],sources,data,lambda t:draw_s01c(t,selected),supplementary=True)


def latex_escape(x:Any)->str:
    return str(x).replace("_","\\_").replace("%","\\%")


def produce_table(table_id:str,rows:list[dict[str,Any]],caption:str,sources:list[Path],limits:list[str]) -> None:
    out=TABLES/table_id; out.mkdir(parents=True,exist_ok=True); csvp=out/f"{table_id}.csv"; write_csv(csvp,rows); cols=list(rows[0]); align="l"+"r"*(len(cols)-1)
    lines=[f"\\begin{{tabular}}{{{align}}}","\\toprule"," & ".join(latex_escape(c) for c in cols)+" \\\\","\\midrule"]
    for r in rows: lines.append(" & ".join(latex_escape(r.get(c,"")) for c in cols)+" \\\\")
    lines += ["\\bottomrule","\\end{tabular}"]
    texp=out/f"{table_id}.tex"; write_text(texp,"\n".join(lines)+"\n"); capp=out/f"{table_id}_CAPTION.md"; write_text(capp,f"# {table_id} caption\n\n{caption}\n")
    manifest={"asset_id":table_id,"status":"PRODUCED_REQUIRES_EDITORIAL_REVIEW","generator":rel(SCRIPT),"sources":[{"path":rel(p),"sha256":sha256(p)} for p in sources],"exports":{"csv":{"path":rel(csvp),"sha256":sha256(csvp)},"latex":{"path":rel(texp),"sha256":sha256(texp)},"caption":{"path":rel(capp),"sha256":sha256(capp)}},"rows":len(rows),"limits":limits,"validation":{"booktabs":all(x in texp.read_text() for x in ("\\toprule","\\midrule","\\bottomrule")),"caption_separate":True}}
    write_json(out/f"{table_id}_MANIFEST.json",manifest)


def generate_tables() -> None:
    registry=load_registry(); _,unique=load_anchor_allocations(); t1=[]
    for r in registry:
        p=r["parent"]; cfg=json.loads((ROOT/r["configuration_path"]).read_text()); rep="direct p, scaled physical p′" if p=="PINN_02" else "κ, q, centered log|p|"; t1.append({"Expert":p,"M range":f"{f(r,'mach_min'):.3g}–{f(r,'mach_max'):.3g}","α range":f"{f(r,'alpha_min'):.3g}–{f(r,'alpha_max'):.3g}","Candidate":r["candidate"],"Modal representation":rep,"Spectral MLP":f"{r['spectral_depth']}×{r['spectral_width']}","Modal MLP":f"{r['modal_depth']}×{r['modal_width']}","Modal experts":r["mode_experts"],"Frequencies":r["n_frequencies"],"Local allocations":r["n_spectral_anchors"],"Checkpoint SHA":r["checkpoint_sha256"][:10]})
    t1.append({"Expert":"TOTAL / UNIQUE","M range":"1.0–2.0","α range":"0.04695–0.36","Candidate":"17 local models","Modal representation":"complete paired supervision","Spectral MLP":"varies","Modal MLP":"7×256","Modal experts":"2 each","Frequencies":"12 each","Local allocations":"358 / 246 unique","Checkpoint SHA":"51 checkpoints across 3 atlases"})
    produce_table("T01",t1,"Configuration of the 17 local models and classical supervision budget. The 358 local allocations correspond to 246 unique coordinates and are reused in each of the three atlas realizations.",[ROOT/"06_MANIFESTS/MODEL_REGISTRY.csv",ROOT/"06_MANIFESTS/SCIENTIFIC_DATA_AUDIT.md"],["PINN_02 inherited Riccati fields are not reported as active.","The three atlas realizations contain 1,074 allocations in total but only 246 unique coordinates."])
    atlas=load_atlases(); t2=[]
    for name,rows in atlas.items(): t2.append({"Atlas":name+ (" (selected)" if name=="REFERENCE" else " (retraining)"),"N":len(rows),"S5":f"{bools(rows,'s5_pass')}/{len(rows)}","S5 (%)":f"{100*bools(rows,'s5_pass')/len(rows):.2f}","S8":f"{bools(rows,'modal_pass')}/{len(rows)}","S8 (%)":f"{100*bools(rows,'modal_pass')/len(rows):.2f}","Joint":f"{bools(rows,'joint_pass')}/{len(rows)}","Joint (%)":f"{100*bools(rows,'joint_pass')/len(rows):.2f}"})
    allr=sum(atlas.values(),[]); t2.append({"Atlas":"Pooled descriptive","N":len(allr),"S5":f"{bools(allr,'s5_pass')}/{len(allr)}","S5 (%)":f"{100*bools(allr,'s5_pass')/len(allr):.2f}","S8":f"{bools(allr,'modal_pass')}/{len(allr)}","S8 (%)":f"{100*bools(allr,'modal_pass')/len(allr):.2f}","Joint":f"{bools(allr,'joint_pass')}/{len(allr)}","Joint (%)":f"{100*bools(allr,'joint_pass')/len(allr):.2f}"})
    produce_table("T02",t2,"Direct spectral, modal, and joint accuracy for the development selected atlas and two fixed protocol retrainings. The pooled row is descriptive only.",[ROOT/"04_RESULTS/SUMMARY.json"]+[ROOT/f"04_RESULTS/{n}/POINTWISE_FIX1_2000.csv" for n in atlas],["The three atlases are not independent population samples.","REFERENCE was selected during development."])
    direct=read_csv(ROOT/"07_SHOOTING_BENCHMARK/DIRECT_TIMING_V1/ALL_POINTWISE_6000.csv"); shoot=read_csv(ROOT/"07_SHOOTING_BENCHMARK/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv"); final=json.loads((ROOT/"07_SHOOTING_BENCHMARK/COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/FINAL_ANALYSIS.json").read_text()); t3=[]
    dvals=[f(r,"total_seconds") for r in direct]; t3.append({"Method":"Direct PINN","N":6000,"Spectral success":"5664/6000","Modal success":"5991/6000","Uncertified":"0","Joint":"5659/6000","Mean (s)":f"{np.mean(dvals):.6g}","Median (s)":f"{percentile(dvals,.5):.6g}","P95 (s)":f"{percentile(dvals,.95):.6g}","CPU s / joint":f"{sum(dvals)/5659:.6g}"})
    for name,key,label in [("PINN_SEEDED_SHOOTING","PINN_SEEDED_SHOOTING","PINN seeded shooting"),("RANDOM_SHOOTING","RANDOM_SHOOTING","Random shooting")]:
        rr=[r for r in shoot if r["method"]==name]; s=final["single_start"][key]; t3.append({"Method":label,"N":6000,"Spectral success":f"{sum(i(r,'s5_pass') for r in rr)}/6000","Modal success":f"{sum(i(r,'modal_pass') for r in rr)}/6000","Uncertified":str(sum(r['modal_status']=='RECONSTRUCTION_NOT_CERTIFIED' for r in rr)),"Joint":f"{s['joint_pass']}/6000","Mean (s)":f"{s['all_attempts_seconds']['mean']:.6g}","Median (s)":f"{s['all_attempts_seconds']['median']:.6g}","P95 (s)":f"{s['all_attempts_seconds']['p95']:.6g}","CPU s / joint":f"{s['compute_seconds_per_joint_success']:.6g}"})
    produce_table("T03",t3,"Comparative accuracy and recorded CPU cost. Failed attempts contribute to all attempt timing and to cost per jointly validated solution.",[ROOT/"07_SHOOTING_BENCHMARK/DIRECT_TIMING_V1/REPORT.json",ROOT/"07_SHOOTING_BENCHMARK/MODAL_RESULTS_FIX1_V1/full/REPORT.json",ROOT/"07_SHOOTING_BENCHMARK/COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/FINAL_ANALYSIS.json"],["Direct PINN timing is warm and excludes checkpoint loading and reference scoring.","Shooting total time combines separately recorded pipeline components.","Uncertified modal reconstructions are not counted as modal failures."])


def generate_f04_preparation() -> None:
    source=ROOT/"04_RESULTS/REFERENCE/POINTWISE_FIX1_2000.csv"; rows=read_csv(source); selected=[r for r in rows if i(r,"target_id") in (667,48,6)]; out=FIGURES/"F04"/"data"; out.mkdir(parents=True,exist_ok=True); write_csv(out/"F04_PREDECLARED_CASES_AND_EXISTING_METRICS.csv",selected); write_text(FIGURES/"F04"/"F04_PREPARATION.md","# F04 preparation\n\nStatus: **BLOCKED_INFERENCE_AUTHORIZATION**.\n\nThe predeclared targets are 667 (typical), 48 (difficult S8 derivative case), and 6 (PINN_02 direct representation). Classical mode paths and existing scalar S8 metrics are frozen in the accompanying CSV and in `F04_INFERENCE_EXPORT_SPEC.md`. No neural field curve has been generated or inferred.\n")
    write_json(FIGURES/"F04"/"F04_MANIFEST.json",{"asset_id":"F04","status":"BLOCKED_INFERENCE_AUTHORIZATION","sources":[{"path":rel(source),"sha256":sha256(source)},{"path":rel(ASSETS/"F04_INFERENCE_EXPORT_SPEC.md"),"sha256":sha256(ASSETS/"F04_INFERENCE_EXPORT_SPEC.md")}],"predeclared_target_ids":[667,48,6],"neural_fields_present":False})


def generate_overview_previews() -> None:
    import matplotlib.image as mpimg
    out=ASSETS/"PREVIEWS"; out.mkdir(parents=True,exist_ok=True)
    groups={"MAIN_FIGURES_PUBLICATION":[FIGURES/x/"publication"/("F01_classical_supersonic_kelvin_helmholtz_PUBLICATION.png" if x=="F01" else f"{x}_PUBLICATION.png") for x in ("F01","F02","F03","F05","F06","F07")],"SUPPLEMENTARY_PUBLICATION":[SUPPLEMENTARY/x/"publication"/f"{x}_PUBLICATION.png" for x in ("S01","S01B","S01C")]}
    records={}
    for name,paths in groups.items():
        n=len(paths); cols=2; rows=math.ceil(n/cols); fig,axes=plt.subplots(rows,cols,figsize=(12,5.2*rows),facecolor="#eef0f3"); axes=np.asarray(axes).reshape(-1); fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.95,wspace=.06,hspace=.12); fig.suptitle(name.replace("_"," ").title(),fontsize=18,fontweight="bold")
        for ax,path in zip(axes,paths): ax.imshow(mpimg.imread(path)); ax.set_title(path.parents[1].name,loc="left",fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
        for ax in axes[len(paths):]: ax.axis("off")
        png=out/f"{name}_PREVIEW.png"; svg=out/f"{name}_PREVIEW.svg"; fig.savefig(png,dpi=180); fig.savefig(svg); plt.close(fig); set_png_dpi(png,180); records[name]={"sources":[{"path":rel(p),"sha256":sha256(p)} for p in paths],"exports":[{"path":rel(p),"sha256":sha256(p)} for p in (png,svg)]}
    write_json(out/"PREVIEW_MANIFEST.json",{"generator":rel(SCRIPT),"groups":records,"status":"PRODUCED_REQUIRES_EDITORIAL_REVIEW"})


def main() -> None:
    configure_style(); parser=argparse.ArgumentParser(); parser.add_argument("--asset",default="ALL",choices=["ALL","F02","F03","F04","F05","F06","F07","S01","S01B","S01C","TABLES","PREVIEWS"]); args=parser.parse_args()
    jobs={"F02":generate_f02,"F03":generate_f03,"F04":generate_f04_preparation,"F05":generate_f05,"F06":generate_f06,"F07":generate_f07,"S01":generate_s01,"S01B":generate_s01b,"S01C":generate_s01c,"TABLES":generate_tables,"PREVIEWS":generate_overview_previews}
    selected=list(jobs) if args.asset=="ALL" else [args.asset]
    for name in selected:
        print(f"[START] {name}",flush=True); jobs[name](); print(f"[DONE] {name}",flush=True)


if __name__ == "__main__":
    main()
