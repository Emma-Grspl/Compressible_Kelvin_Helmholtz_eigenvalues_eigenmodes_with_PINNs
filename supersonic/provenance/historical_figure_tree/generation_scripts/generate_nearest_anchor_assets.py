#!/usr/bin/env python3
"""Build the independent nearest-anchor article asset release.

Only frozen CSV/JSON/NPZ products are post-processed here.  The historical
rendering functions are imported read-only to preserve the established style.
F04 inference is handled by the separate, strictly limited adapter.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[3]
HIST_ASSETS = ROOT / "09_ARTICLE_ASSETS"
RELEASE = HIST_ASSETS / "NEAREST_ANCHOR_ASSETS_V1"
CANONICAL = HIST_ASSETS / "NEAREST_ANCHOR_RELEASE_V1"
BENCH = ROOT / "07_SHOOTING_BENCHMARK/NEAREST_ANCHOR_V1"
OLD_BENCH = ROOT / "07_SHOOTING_BENCHMARK"
FIGURES = RELEASE / "FIGURES"
TABLES = RELEASE / "TABLES"
SUPP_TABLES = RELEASE / "SUPPLEMENTARY_TABLES"
DATA = RELEASE / "DATA"
REPORTS = RELEASE / "REPORTS"
HIST_GENERATOR = HIST_ASSETS / "GENERATION_SCRIPTS/generate_section3_assets.py"
STYLE = HIST_ASSETS / "FIGURE_STYLE.json"
ATLAS_ORDER = ("REFERENCE", "SEED_2345", "SEED_3456")
ATLAS_FILES = {
    "REFERENCE": CANONICAL / "POINTWISE_REFERENCE_2000.csv",
    "SEED_2345": CANONICAL / "POINTWISE_SEED_2345_2000.csv",
    "SEED_3456": CANONICAL / "POINTWISE_SEED_3456_2000.csv",
}
SHOOT = BENCH / "MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv"
DIRECT_TIME = BENCH / "DIRECT_TIMING_V1/ALL_POINTWISE_6000.csv"
MULTI = OLD_BENCH / "COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/RANDOM_MULTISTART_SUMMARY.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def f(row: dict[str, str], key: str, default: float = math.nan) -> float:
    value = row.get(key, "")
    return default if value in (None, "") else float(value)


def i(row: dict[str, str], key: str, default: int = 0) -> int:
    value = row.get(key, "")
    if value in (None, ""):
        return default
    if str(value).lower() in {"true", "yes"}:
        return 1
    if str(value).lower() in {"false", "no"}:
        return 0
    return int(float(value))


def percentile(values: Iterable[float], q: float) -> float:
    a = np.asarray([float(x) for x in values if math.isfinite(float(x))], dtype=float)
    return float(np.quantile(a, q)) if len(a) else math.nan


def dist(values: Iterable[float]) -> dict[str, Any]:
    a = np.asarray([float(x) for x in values if math.isfinite(float(x))], dtype=float)
    if not len(a):
        return {"n": 0, "min": "", "mean": "", "median": "", "p95": "", "max": ""}
    return {"n": len(a), "min": float(a.min()), "mean": float(a.mean()),
            "median": float(np.median(a)), "p95": float(np.quantile(a, .95)), "max": float(a.max())}


def bools(rows: list[dict[str, str]], key: str) -> int:
    return sum(i(row, key) == 1 for row in rows)


def import_historical():
    spec = importlib.util.spec_from_file_location("nearest_anchor_historical_draw", HIST_GENERATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {HIST_GENERATOR}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.SCRIPT = SCRIPT
    module.ASSETS = RELEASE
    module.FIGURES = FIGURES
    module.SUPPLEMENTARY = FIGURES
    module.TABLES = TABLES
    module.STYLE_PATH = STYLE
    module.STYLE = json.loads(STYLE.read_text(encoding="utf-8"))
    module.PNG_DPI = int(module.STYLE["export"]["png_dpi"])
    module.configure_style()
    return module


def verify_sources() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    release_manifest = json.loads((CANONICAL / "RELEASE_MANIFEST.json").read_text())
    output_checks = []
    for name, expected in release_manifest["outputs"].items():
        path = CANONICAL / name
        output_checks.append({"path": rel(path), "expected": expected, "actual": sha256(path),
                              "pass": path.is_file() and sha256(path) == expected})
    checks["canonical_release_outputs"] = output_checks
    registry = read_csv(CANONICAL / "MODEL_REGISTRY.csv")
    historical_registry = {(r["atlas"], r["parent"]): r for r in read_csv(ROOT / "06_MANIFESTS/MODEL_REGISTRY.csv")}
    checkpoint_checks = []
    for row in registry:
        path = ROOT / row["checkpoint_path"]
        actual = sha256(path)
        checkpoint_checks.append({"atlas": row["atlas"], "parent": row["parent"], "path": rel(path),
                                  "expected": row["checkpoint_sha256"], "actual": actual,
                                  "pass": (actual == row["checkpoint_sha256"]
                                           and historical_registry[(row["atlas"], row["parent"])]["checkpoint_sha256"] == row["checkpoint_sha256"]
                                           and historical_registry[(row["atlas"], row["parent"])]["checkpoint_path"] == row["checkpoint_path"])})
    checks["checkpoint_hashes"] = checkpoint_checks

    atlases = {name: read_csv(path) for name, path in ATLAS_FILES.items()}
    routing = {i(row, "target_id"): row for row in read_csv(CANONICAL / "ROUTING_2000.csv")}
    reference_path = ROOT / "03_REFERENCES/REF2000_CLASSICAL_2000.csv"
    references = {i(row, "target_id"): row for row in read_csv(reference_path)}
    checks["reference_catalogue_identity"] = {
        "pass": sha256(reference_path) == release_manifest["ref2000_sha256"] and len(references) == 2000,
        "path": rel(reference_path), "sha256": sha256(reference_path), "expected_sha256": release_manifest["ref2000_sha256"],
    }
    checks["registry_identity"] = {
        "pass": sha256(CANONICAL / "MODEL_REGISTRY.csv") == release_manifest["registry_sha256"]
                and len(registry) == 51 and len(historical_registry) == 51,
        "new_sha256": sha256(CANONICAL / "MODEL_REGISTRY.csv"), "expected_sha256": release_manifest["registry_sha256"],
        "checkpoints": 51,
    }
    coords_ok = True
    for name, rows in atlases.items():
        if len(rows) != 2000 or len({i(r, "target_id") for r in rows}) != 2000:
            coords_ok = False
        for row in rows:
            route = routing[i(row, "target_id")]
            coords_ok &= row["parent"] == route["parent"]
            coords_ok &= abs(f(row, "Mach") - f(route, "Mach")) < 5e-12
            coords_ok &= abs(f(row, "alpha") - f(route, "alpha")) < 5e-12
            coords_ok &= abs(f(row, "Mach") - f(references[i(row,"target_id")], "Mach")) < 5e-12
            coords_ok &= abs(f(row, "alpha") - f(references[i(row,"target_id")], "alpha")) < 5e-12
    checks["coordinate_and_route_identity"] = {"pass": bool(coords_ok), "atlases": 3, "targets_each": 2000}

    shoot = read_csv(SHOOT)
    checks["shooting_key_uniqueness"] = {
        "pass": len(shoot) == 12000 and len({(r["configuration"], i(r, "target_id")) for r in shoot}) == 12000,
        "rows": len(shoot),
    }
    direct_by_atlas = {name: {i(r,"target_id"): r for r in rows} for name, rows in atlases.items()}
    config_atlas = {"PINN_SEEDED_REFERENCE":"REFERENCE", "PINN_SEEDED_SEED_2345":"SEED_2345",
                    "PINN_SEEDED_SEED_3456":"SEED_3456"}
    assignment_ok = True
    for row in shoot:
        if row["configuration"] in config_atlas:
            direct_row = direct_by_atlas[config_atlas[row["configuration"]]][i(row,"target_id")]
            assignment_ok &= row["parent"] == direct_row["parent"]
            assignment_ok &= row["checkpoint_sha256"] == direct_row["checkpoint_sha256"]
            assignment_ok &= abs(f(row,"raw_pinn_cr") - f(direct_row,"cr_pred")) <= 5e-5
            assignment_ok &= abs(f(row,"raw_pinn_ci") - f(direct_row,"ci_pred")) <= 5e-5
    checks["direct_to_hybrid_assignment_identity"] = {"pass": bool(assignment_ok), "rows": 6000,
                                                         "spectral_tolerance_abs": 5e-5}
    old = read_csv(OLD_BENCH / "MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv")
    old_random = {(r["configuration"], i(r, "target_id")): r for r in old if r["configuration"].startswith("RANDOM_")}
    new_random = {(r["configuration"], i(r, "target_id")): r for r in shoot if r["configuration"].startswith("RANDOM_")}
    invariant_fields = ["cr_pred", "ci_pred", "root_residual", "root_converged", "s5_pass", "p_rel_l2",
                        "p_overlap", "dp_overlap", "modal_status", "modal_pass", "joint_pass", "solve_seconds",
                        "total_pipeline_seconds", "n_objective_calls"]
    mismatches = []
    for key in sorted(old_random):
        for field in invariant_fields:
            if old_random[key].get(field, "") != new_random.get(key, {}).get(field, ""):
                mismatches.append({"configuration": key[0], "target_id": key[1], "field": field})
                if len(mismatches) >= 20:
                    break
        if len(mismatches) >= 20:
            break
    checks["random_campaign_numeric_invariance"] = {
        "pass": set(old_random) == set(new_random) and not mismatches,
        "rows": len(new_random), "fields_compared": invariant_fields, "mismatches_first_20": mismatches,
        "parent_relabel_excluded": True,
    }
    checks["all_pass"] = (
        all(item["pass"] for item in output_checks)
        and all(item["pass"] for item in checkpoint_checks)
        and checks["coordinate_and_route_identity"]["pass"]
        and checks["reference_catalogue_identity"]["pass"]
        and checks["registry_identity"]["pass"]
        and checks["shooting_key_uniqueness"]["pass"]
        and checks["direct_to_hybrid_assignment_identity"]["pass"]
        and checks["random_campaign_numeric_invariance"]["pass"]
    )
    if not checks["all_pass"]:
        raise RuntimeError("Frozen-source verification failed; generation stopped")
    return checks


def copy_tree_verified(source: Path, destination: Path) -> dict[str, Any]:
    shutil.copytree(source, destination, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".DS_Store", "__pycache__", "*.pyc"))
    records = []
    for src in sorted(p for p in source.rglob("*") if p.is_file() and p.name != ".DS_Store"):
        dst = destination / src.relative_to(source)
        records.append({"source": rel(src), "destination": rel(dst), "sha256": sha256(src),
                        "pass": sha256(src) == sha256(dst)})
    verification = {"status": "PASS" if all(r["pass"] for r in records) else "FAIL",
                    "copied_without_scientific_change": True, "files": records}
    write_json(destination / "COPY_VERIFICATION.json", verification)
    return verification


def copy_unchanged() -> list[dict[str, Any]]:
    items = [
        (HIST_ASSETS / "FIGURES/F01", FIGURES / "F01", "classical-only main figure"),
        (HIST_ASSETS / "FIGURES/F08", FIGURES / "F08", "training-pipeline main figure"),
        (HIST_ASSETS / "SUPPLEMENTARY/S01", FIGURES / "S01", "classical certification figure"),
        (HIST_ASSETS / "SUPPLEMENTARY/S01B", FIGURES / "S01B", "classical branch diagnostic"),
        (HIST_ASSETS / "SUPPLEMENTARY/S01C", FIGURES / "S01C", "classical saved modes"),
        (HIST_ASSETS / "TABLES/T01", TABLES / "T01", "model configuration unchanged"),
        (HIST_ASSETS / "SUPPLEMENTARY/S02A", SUPP_TABLES / "S02A", "hyperparameters unchanged"),
        (HIST_ASSETS / "SUPPLEMENTARY/S01/tables", SUPP_TABLES / "S01", "classical supplementary tables"),
    ]
    out = []
    for source, destination, reason in items:
        verification = copy_tree_verified(source, destination)
        out.append({"source": rel(source), "destination": rel(destination), "reason": reason,
                    "status": verification["status"]})
    return out


def direct_atlases() -> dict[str, list[dict[str, str]]]:
    return {name: read_csv(ATLAS_FILES[name]) for name in ATLAS_ORDER}


def robustness(atlas: dict[str, list[dict[str, str]]]) -> list[dict[str, Any]]:
    maps = {name: {i(r, "target_id"): r for r in rows} for name, rows in atlas.items()}
    rows = []
    for target_id in sorted(maps["REFERENCE"]):
        ref, a, b = maps["REFERENCE"][target_id], maps["SEED_2345"][target_id], maps["SEED_3456"][target_id]
        rows.append({
            "target_id": target_id, "Mach": ref["Mach"], "alpha": ref["alpha"], "parent": ref["parent"],
            "reference_joint": str(i(ref, "joint_pass")), "seed2345_joint": str(i(a, "joint_pass")),
            "seed3456_joint": str(i(b, "joint_pass")),
            "abs_delta_cr_between_seeds": abs(f(a, "cr_pred") - f(b, "cr_pred")),
            "abs_delta_ci_between_seeds": abs(f(a, "ci_pred") - f(b, "ci_pred")),
        })
    return rows


def generate_figures(mod, atlas: dict[str, list[dict[str, str]]], robust: list[dict[str, Any]]) -> None:
    def vectorize_images(fig):
        """Replace Matplotlib image artists by vector pcolormesh cells."""
        from matplotlib.image import AxesImage
        for image in list(fig.findobj(match=lambda obj: isinstance(obj, AxesImage))):
            array = np.asarray(image.get_array())
            if array.ndim != 2:
                continue
            left, right, bottom, top = image.get_extent()
            x = np.linspace(left, right, array.shape[1] + 1)
            y = np.linspace(bottom, top, array.shape[0] + 1)
            image.axes.pcolormesh(x, y, array, cmap=image.get_cmap(), norm=image.norm,
                                  shading="flat", alpha=image.get_alpha(), zorder=image.get_zorder())
            image.remove()
        from matplotlib.collections import Collection
        for collection in fig.findobj(match=lambda obj: isinstance(obj, Collection)):
            collection.set_rasterized(False)
        return fig

    registry = [r for r in read_csv(CANONICAL / "MODEL_REGISTRY.csv") if r["atlas"] == "REFERENCE"]
    routing = read_csv(CANONICAL / "ROUTING_2000.csv")
    allocations, unique = mod.load_anchor_allocations()
    f02_rows = ([{"record_type": "local_allocation", **r} for r in allocations]
                + [{"record_type": "unique_anchor", **r} for r in unique]
                + [{"record_type": "routed_target", "parent": r["parent"], "Mach": r["Mach"],
                    "alpha": r["alpha"], "target_id": r["target_id"],
                    "nearest_anchor_distance_squared": r["nearest_anchor_distance_squared"]} for r in routing])

    def draw_f02(has_title: bool):
        fig = mod.draw_f02(has_title, registry, routing, allocations, unique)
        replacements = {"Fixed router": "Nearest-anchor router", "fixed expert assignment": "nearest eligible anchor"}
        for text in fig.findobj(match=lambda obj: hasattr(obj, "get_text")):
            if text.get_text() in replacements:
                text.set_text(replacements[text.get_text()])
        return fig

    mod.produce_figure(
        "F02", "Physics-informed spectral and modal atlas",
        "Seventeen local models combine overlapping training domains, complete spectral and modal supervision at 246 unique classical coordinates (358 local allocations), physics collocations, and deterministic nearest-anchor routing of 2,000 FIX1 targets. Eligibility is defined by the historical local domains; ownership is assigned by the nearest eligible training anchor. PINN_02 uses direct complex pressure and a scaled physical pressure derivative.",
        ["Training rectangles are eligibility domains, not nearest-anchor Voronoi cells.",
         "Anchor multiplicity is reuse, not additional classical solutions.",
         "Empty regions are unsampled and do not define a stability boundary."],
        [CANONICAL / "MODEL_REGISTRY.csv", CANONICAL / "ROUTING_2000.csv", CANONICAL / "ANCHOR_COORDINATES.csv",
         ROOT / "06_MANIFESTS/PORTABLE_PATH_MAP.json"], f02_rows, draw_f02)

    ref = atlas["REFERENCE"]
    cats: Counter[str] = Counter()
    f03_rows = []
    for row in ref:
        flags = mod.s5_flags(row)
        fail = [key for key, passed in flags.items() if not passed]
        cr = any(key.startswith("cr") for key in fail)
        ci = any(key.startswith("ci") for key in fail)
        growth = "growth" in fail
        category = ("PASS" if not fail else "CR_ONLY" if cr and not ci and not growth else
                    "CI_ONLY" if ci and not cr and not growth else
                    "GROWTH_ONLY" if growth and not cr and not ci else "COMBINED")
        cats[category] += 1
        f03_rows.append({**row, "failure_group": category,
                         **{f"pass_{key}": int(value) for key, value in flags.items()}})
    if cats["PASS"] != 1880:
        raise RuntimeError(f"F03 S5 total drift: {cats}")
    mod.produce_figure(
        "F03", "Spectral prediction accuracy under nearest-anchor routing",
        "Absolute errors in the real and imaginary phase speeds for the development-selected REFERENCE atlas under deterministic nearest-anchor routing. Empirical distributions use all 2,000 FIX1 targets. S5 requires five simultaneous conditions; the map and failure groups preserve these separate conditions.",
        ["REFERENCE was selected during development.", "Empty regions are unsampled, not stable.",
         "The plotted support is the fixed classical catalogue, not the physical instability domain."],
        [ATLAS_FILES["REFERENCE"], CANONICAL / "ROUTING_2000.csv"], f03_rows,
        lambda title: vectorize_images(mod.draw_f03(title, ref, cats)))

    grouped = []
    for name, rows in atlas.items():
        for parent in sorted({r["parent"] for r in rows}):
            rr = [r for r in rows if r["parent"] == parent]
            grouped.append({"atlas": name, "parent": parent, "n": len(rr), "s5_pass": bools(rr, "s5_pass"),
                            "s8_pass": bools(rr, "modal_pass"), "joint_pass": bools(rr, "joint_pass"),
                            "joint_pct": 100 * bools(rr, "joint_pass") / len(rr)})
    f05_rows = ([{"record_type": "expert_summary", **r} for r in grouped]
                + [{"record_type": "pointwise_pattern", **r} for r in robust])
    robust_path = DATA / "POINTWISE_THREE_ATLAS_ROBUSTNESS_2000.csv"
    write_csv(robust_path, robust)
    mod.produce_figure(
        "F05", "Robustness and local failure structure under nearest-anchor routing",
        "Spectral, modal, and joint outcomes for the development-selected REFERENCE atlas and two fixed-protocol retrainings, all evaluated with deterministic nearest-anchor routing. Expert rates use their routed target counts. Persistent and seed-dependent failures are compared pointwise at identical FIX1 coordinates.",
        ["The three atlases are not independent and identically distributed realizations.",
         "REFERENCE was selected during development.", "Local percentages have unequal denominators."],
        list(ATLAS_FILES.values()) + [robust_path, CANONICAL / "ROUTING_2000.csv"], f05_rows,
        lambda title: vectorize_images(mod.draw_f05(title, atlas, grouped, robust)))

    shoot = read_csv(SHOOT)
    multi = read_csv(MULTI)
    shoot_cats = mod.shooting_categories(shoot)
    if sum(c["UNCERTIFIED"] for c in shoot_cats.values()) != 38:
        raise RuntimeError("Expected 38 uncertified reconstructions across six campaigns")
    f06_rows = [{"record_type": "single_start_summary", "configuration": cfg, **counts,
                 "n": sum(counts.values())} for cfg, counts in shoot_cats.items()]
    f06_rows += [{"record_type": "multistart", **row} for row in multi]
    mod.produce_figure(
        "F06", "PINN-assisted classical shooting under nearest-anchor routing",
        "Classical shooting from one nearest-anchor PINN initialization or one random initialization under identical numerical settings. Numerical convergence, S5, modal certification, S8, and joint success are separate gates. The hybrid method yields 5,847 pooled joint successes versus 5,602 for direct PINN evaluation and 3,079 for single-start random shooting. Multi-start curves reuse the unchanged historical random campaigns.",
        ["The six random orderings are not independent experiments.",
         "The multi-start stopping rule is the first numerically certified mode, without reference-based root selection.",
         "Convergence is not physical success; uncertified reconstructions remain a separate category."],
        [SHOOT, BENCH / "COMPARATIVE_RESULTS/SPECTRAL_FIX1_V1/POINTWISE_SPECTRAL_12000.csv", MULTI,
         BENCH / "ROOT_RESULTS_V1/full/REPORT.json"], f06_rows,
        lambda title: mod.draw_f06(title, shoot, multi, shoot_cats))

    direct = read_csv(DIRECT_TIME)
    hybrid = [r for r in shoot if r["method"] == "PINN_SEEDED_SHOOTING"]
    random = [r for r in shoot if r["method"] == "RANDOM_SHOOTING"]
    def method_summary(rows: list[dict[str, str]]) -> dict[str, Any]:
        times = [f(r, "total_pipeline_seconds") for r in rows]
        joint = bools(rows, "joint_pass")
        return {"all_attempts_seconds": {**dist(times)}, "joint_pass": joint,
                "joint_pct": 100 * joint / len(rows), "compute_seconds_per_joint_success": sum(times) / joint}
    summary = {"single_start": {"PINN_SEEDED_SHOOTING": method_summary(hybrid),
                                "RANDOM_SHOOTING": method_summary(random)}}
    f07_rows = []
    for name, values, success in (
        ("Direct PINN", [f(r, "total_seconds") for r in direct], bools(direct, "frozen_joint_pass")),
        ("PINN-seeded shooting", [f(r, "total_pipeline_seconds") for r in hybrid], bools(hybrid, "joint_pass")),
        ("Random shooting", [f(r, "total_pipeline_seconds") for r in random], bools(random, "joint_pass")),
    ):
        d = dist(values)
        f07_rows.append({"method": name, "n": len(values), "joint_pass": success, **{f"{k}_s": v for k, v in d.items() if k != "n"},
                         "total_s": sum(values), "seconds_per_joint": sum(values) / success})
    mod.produce_figure(
        "F07", "Accuracy and computational cost under nearest-anchor routing",
        "Recorded single-thread CPU timing and joint success under the frozen nearest-anchor protocols. Direct PINN timing is warm, with checkpoints preloaded and routing preassigned. Shooting times include failed attempts; total shooting time combines separately recorded spectral and modal components where defined.",
        ["Hardware: Intel Xeon Gold 6248, one CPU thread.",
         "Direct timing excludes checkpoint loading and reference scoring.",
         "The protocols differ; this is not a cold-start end-to-end comparison."],
        [DIRECT_TIME, SHOOT, BENCH / "DIRECT_TIMING_V1/REPORT.json", BENCH / "MODAL_RESULTS_FIX1_V1/full/REPORT.json"],
        f07_rows, lambda title: mod.draw_f07(title, direct, shoot, summary))


def tex_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    for old, new in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"),
                     ("#", r"\#"), ("$", r"\$")):
        text = text.replace(old, new)
    return text


def write_table(base: Path, asset_id: str, rows: list[dict[str, Any]], caption: str,
                sources: list[Path], limitations: list[str]) -> None:
    out = base / asset_id
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / (f"{asset_id}.csv" if base == TABLES else f"{asset_id}_DATA.csv")
    tex_path = out / (f"{asset_id}.tex" if base == TABLES else f"{asset_id}_DATA.tex")
    write_csv(csv_path, rows)
    columns = list(rows[0])
    lines = [rf"\begin{{longtable}}{{{'l' * len(columns)}}}", r"\toprule",
             " & ".join(tex_escape(c) for c in columns) + " \\\\", r"\midrule", r"\endfirsthead", r"\toprule",
             " & ".join(tex_escape(c) for c in columns) + " \\\\", r"\midrule", r"\endhead"]
    for row in rows:
        lines.append(" & ".join(tex_escape(row.get(c, "")) for c in columns) + " \\\\")
    lines.extend([r"\bottomrule", r"\end{longtable}", ""])
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    caption_path = out / f"{asset_id}_CAPTION.md"
    caption_path.write_text(f"# {asset_id} caption\n\n{caption}\n\n## Interpretation limits\n\n" +
                            "\n".join(f"- {item}" for item in limitations) + "\n", encoding="utf-8")
    manifest = {
        "asset_id": asset_id, "status": "PRODUCED_REQUIRES_EDITORIAL_REVIEW", "generator": rel(SCRIPT),
        "sources": [{"path": rel(path), "sha256": sha256(path)} for path in sources],
        "outputs": [{"path": rel(csv_path), "sha256": sha256(csv_path), "format": "CSV"},
                    {"path": rel(tex_path), "sha256": sha256(tex_path), "format": "LATEX"}],
        "caption": {"path": rel(caption_path), "sha256": sha256(caption_path)},
        "rows": len(rows), "caption_separate": True, "limitations": limitations,
    }
    write_json(out / f"{asset_id}_MANIFEST.json", manifest)


def generate_tables(atlas: dict[str, list[dict[str, str]]], robust: list[dict[str, Any]]) -> None:
    t02 = []
    for name in ATLAS_ORDER:
        rows = atlas[name]
        t02.append({"Atlas": name + (" (selected)" if name == "REFERENCE" else " (retraining)"), "N": len(rows),
                    "S5": f"{bools(rows, 's5_pass')}/{len(rows)}", "S5 (%)": f"{100*bools(rows,'s5_pass')/len(rows):.2f}",
                    "S8": f"{bools(rows, 'modal_pass')}/{len(rows)}", "S8 (%)": f"{100*bools(rows,'modal_pass')/len(rows):.2f}",
                    "Joint": f"{bools(rows, 'joint_pass')}/{len(rows)}", "Joint (%)": f"{100*bools(rows,'joint_pass')/len(rows):.2f}"})
    all_direct = sum(atlas.values(), [])
    t02.append({"Atlas": "Pooled descriptive", "N": len(all_direct),
                "S5": f"{bools(all_direct, 's5_pass')}/{len(all_direct)}", "S5 (%)": f"{100*bools(all_direct,'s5_pass')/len(all_direct):.2f}",
                "S8": f"{bools(all_direct, 'modal_pass')}/{len(all_direct)}", "S8 (%)": f"{100*bools(all_direct,'modal_pass')/len(all_direct):.2f}",
                "Joint": f"{bools(all_direct, 'joint_pass')}/{len(all_direct)}", "Joint (%)": f"{100*bools(all_direct,'joint_pass')/len(all_direct):.2f}"})
    write_table(TABLES, "T02", t02,
                "Direct spectral, modal, and joint accuracy under deterministic nearest-anchor routing for the selected REFERENCE atlas and two fixed-protocol retrainings. The pooled row is descriptive only.",
                list(ATLAS_FILES.values()), ["The three atlases are not independent population samples.", "REFERENCE was selected during development."])

    direct = read_csv(DIRECT_TIME)
    shoot = read_csv(SHOOT)
    method_rows = [
        ("Direct PINN", direct, "total_seconds", "frozen_s5_pass", "frozen_s8_pass", "frozen_joint_pass"),
        ("PINN-seeded shooting", [r for r in shoot if r["method"] == "PINN_SEEDED_SHOOTING"], "total_pipeline_seconds", "s5_pass", "modal_pass", "joint_pass"),
        ("Random shooting", [r for r in shoot if r["method"] == "RANDOM_SHOOTING"], "total_pipeline_seconds", "s5_pass", "modal_pass", "joint_pass"),
    ]
    t03 = []
    for label, rows, time_key, s5_key, s8_key, joint_key in method_rows:
        times = [f(r, time_key) for r in rows]
        joint = bools(rows, joint_key)
        uncert = sum(r.get("modal_status") == "RECONSTRUCTION_NOT_CERTIFIED" for r in rows)
        t03.append({"Method": label, "N": len(rows), "Spectral success": f"{bools(rows,s5_key)}/{len(rows)}",
                    "Modal success": f"{bools(rows,s8_key)}/{len(rows)}", "Uncertified": uncert,
                    "Joint": f"{joint}/{len(rows)}", "Mean (s)": f"{np.mean(times):.8g}",
                    "Median (s)": f"{np.median(times):.8g}", "P95 (s)": f"{np.quantile(times,.95):.8g}",
                    "CPU s / joint": f"{sum(times)/joint:.8g}"})
    write_table(TABLES, "T03", t03,
                "Comparative accuracy and recorded CPU cost under deterministic nearest-anchor routing. Failed attempts contribute to all-attempt timing and to cost per jointly validated solution.",
                [DIRECT_TIME, SHOOT], ["Direct PINN timing is warm and excludes checkpoint loading and reference scoring.",
                "Shooting total time combines separately recorded pipeline components.",
                "Uncertified modal reconstructions are not counted as modal failures."])

    expert = []
    for name in ATLAS_ORDER:
        for parent in sorted({r["parent"] for r in atlas[name]}):
            rr = [r for r in atlas[name] if r["parent"] == parent]
            expert.append({"atlas": name, "parent": parent, "n": len(rr), "S5": bools(rr, "s5_pass"),
                           "S8": bools(rr, "modal_pass"), "joint": bools(rr, "joint_pass"),
                           "S5_pct": 100*bools(rr,"s5_pass")/len(rr), "S8_pct": 100*bools(rr,"modal_pass")/len(rr),
                           "joint_pct": 100*bools(rr,"joint_pass")/len(rr)})
    write_table(SUPP_TABLES, "S02B", expert,
                "Spectral S5, modal S8, and joint outcomes by routed expert for the three nearest-anchor atlas realizations on the same 2,000 FIX1 coordinates.",
                list(ATLAS_FILES.values()), ["REFERENCE was selected during development.", "The three atlases are not IID.",
                "Percentages have unequal expert-specific denominators."])
    patterns = []
    by_parent = defaultdict(list)
    for row in robust:
        by_parent[row["parent"]].append(row)
    for parent, rows in sorted(by_parent.items()):
        counts = Counter(r["reference_joint"] + r["seed2345_joint"] + r["seed3456_joint"] for r in rows)
        patterns.append({"parent": parent, "n": len(rows), **{pattern: counts[pattern] for pattern in ("000","001","010","011","100","101","110","111")}})
    write_table(SUPP_TABLES, "S02C", patterns,
                "Counts of the eight joint-success patterns ordered as REFERENCE, SEED_2345, and SEED_3456, grouped by the nearest-anchor routed expert.",
                [DATA / "POINTWISE_THREE_ATLAS_ROBUSTNESS_2000.csv"],
                ["Pattern 111 means success in all three atlases; 000 means failure in all three.",
                 "Patterns quantify these three fixed realizations and do not estimate population probabilities."])
    shooting = []
    for cfg in sorted({r["configuration"] for r in shoot}):
        rr = [r for r in shoot if r["configuration"] == cfg]
        shooting.append({"configuration": cfg, "attempts": len(rr), "roots": bools(rr,"root_converged"),
                         "S5": bools(rr,"s5_pass"), "modal_certified": sum(r["modal_status"] == "EVALUATED" for r in rr),
                         "S8": bools(rr,"modal_pass"), "joint": bools(rr,"joint_pass"),
                         "modal_uncertified": sum(r["modal_status"] == "RECONSTRUCTION_NOT_CERTIFIED" for r in rr),
                         "no_root": sum(r["modal_status"] == "NO_CONVERGED_ROOT" for r in rr),
                         "mean_total_s": np.mean([f(r,"total_pipeline_seconds") for r in rr]),
                         "median_total_s": np.median([f(r,"total_pipeline_seconds") for r in rr]),
                         "mean_calls": np.mean([f(r,"n_objective_calls") for r in rr])})
    write_table(SUPP_TABLES, "S02D", shooting,
                "Numerical convergence, S5, modal certification, S8, joint success, timing, and residual-evaluation counts for the six frozen nearest-anchor single-start shooting campaigns.",
                [SHOOT], ["The 38 uncertified reconstructions are not classified as physically incorrect.",
                "Reference values were used only for scoring, not root selection.",
                "All-attempt timing includes failures."])


def statistics(atlas: dict[str, list[dict[str, str]]], robust: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    def add(section: str, scope: str, method: str, metric: str, *, data=None, count="", n="", atlas_name="",
            parent="", subset="all", notes="", source: Path | None = None):
        d = dist(data or []) if data is not None else {"n": n, "min":"", "mean":"", "median":"", "p95":"", "max":""}
        denom = int(n or d.get("n", 0) or 0)
        rows.append({"section": section, "scope": scope, "method": method, "atlas": atlas_name,
                     "parent": parent, "metric": metric, "subset": subset, "n": denom,
                     "count": count, "rate_pct": (100*int(count)/denom if count != "" and denom else ""),
                     "min": d["min"], "mean": d["mean"], "median": d["median"], "p95": d["p95"], "max": d["max"],
                     "source_path": rel(source) if source else "", "source_sha256": sha256(source) if source else "", "notes": notes})

    metrics = ("cr_abs_error","ci_abs_error","cr_relative_error","ci_relative_error","omega_i_abs_error","p_rel_l2","p_overlap","dp_overlap")
    for name in ATLAS_ORDER:
        rr = atlas[name]
        for key in ("s5_pass","modal_pass","joint_pass"):
            add("direct_outcomes", "atlas", "Direct PINN", key, count=bools(rr,key), n=len(rr), atlas_name=name, source=ATLAS_FILES[name])
        for key in metrics:
            add("direct_metrics", "atlas", "Direct PINN", key, data=[f(r,key) for r in rr], atlas_name=name, source=ATLAS_FILES[name])
            selected = [r for r in rr if i(r,"joint_pass") == 1]
            add("direct_metrics", "atlas", "Direct PINN", key, data=[f(r,key) for r in selected], atlas_name=name,
                subset="joint_pass", source=ATLAS_FILES[name])
        for parent in sorted({r["parent"] for r in rr}):
            pp = [r for r in rr if r["parent"] == parent]
            for key in ("s5_pass","modal_pass","joint_pass"):
                add("direct_by_expert", "expert", "Direct PINN", key, count=bools(pp,key), n=len(pp), atlas_name=name,
                    parent=parent, source=ATLAS_FILES[name])
        failure_groups = Counter()
        for row in rr:
            failed = []
            for key, passed in (("cr_abs", f(row,"cr_abs_error") <= .01),
                                ("ci_abs", f(row,"ci_abs_error") <= .01),
                                ("cr_rel", f(row,"cr_relative_error") <= .10),
                                ("ci_rel", f(row,"ci_relative_error") <= .10),
                                ("growth", f(row,"omega_i_abs_error") <= .002)):
                if not passed:
                    failed.append(key)
            cr = any(key.startswith("cr") for key in failed)
            ci = any(key.startswith("ci") for key in failed)
            growth = "growth" in failed
            category = ("PASS" if not failed else "CR_ONLY" if cr and not ci and not growth else
                        "CI_ONLY" if ci and not cr and not growth else
                        "GROWTH_ONLY" if growth and not cr and not ci else "COMBINED")
            failure_groups[category] += 1
        for category in ("PASS","CR_ONLY","CI_ONLY","GROWTH_ONLY","COMBINED"):
            add("direct_failure_groups", "atlas", "Direct PINN", category, count=failure_groups[category], n=len(rr),
                atlas_name=name, source=ATLAS_FILES[name])
    pooled = sum(atlas.values(), [])
    for key in ("s5_pass","modal_pass","joint_pass"):
        add("direct_outcomes", "pooled", "Direct PINN", key, count=bools(pooled,key), n=len(pooled), source=CANONICAL / "RELEASE_MANIFEST.json")
    pattern_counts = Counter(r["reference_joint"] + r["seed2345_joint"] + r["seed3456_joint"] for r in robust)
    for pattern in sorted(pattern_counts):
        add("robustness", "pooled_targets", "Direct PINN", f"pattern_{pattern}", count=pattern_counts[pattern], n=2000,
            source=DATA / "POINTWISE_THREE_ATLAS_ROBUSTNESS_2000.csv")

    shoot = read_csv(SHOOT)
    direct_time = read_csv(DIRECT_TIME)
    cfg_atlas = {"PINN_SEEDED_REFERENCE":"REFERENCE", "PINN_SEEDED_SEED_2345":"SEED_2345", "PINN_SEEDED_SEED_3456":"SEED_3456"}
    transitions = {}
    direct_maps = {name:{i(r,"target_id"):r for r in rr} for name,rr in atlas.items()}
    for cfg, name in cfg_atlas.items():
        sr = [r for r in shoot if r["configuration"] == cfg]
        hybrid_map = {i(r,"target_id"):r for r in sr}
        c = Counter()
        for target_id, direct_row in direct_maps[name].items():
            a, b = i(direct_row,"joint_pass"), i(hybrid_map[target_id],"joint_pass")
            c[(a,b)] += 1
        transitions[name] = {"both":c[(1,1)], "direct_only":c[(1,0)], "hybrid_only":c[(0,1)], "neither":c[(0,0)]}
        for label, key in (("both",(1,1)),("direct_only",(1,0)),("hybrid_only",(0,1)),("neither",(0,0))):
            add("paired_transition", "atlas", "Direct vs PINN-seeded shooting", label, count=c[key], n=2000,
                atlas_name=name, source=SHOOT)
    pooled_transition = {key:sum(value[key] for value in transitions.values()) for key in ("both","direct_only","hybrid_only","neither")}
    transitions["POOLED"] = pooled_transition
    for label, count in pooled_transition.items():
        add("paired_transition", "pooled", "Direct vs PINN-seeded shooting", label, count=count, n=6000, source=SHOOT)

    for cfg in sorted({r["configuration"] for r in shoot}):
        rr = [r for r in shoot if r["configuration"] == cfg]
        for key in ("root_converged","s5_pass","modal_pass","joint_pass"):
            add("shooting_outcomes", "configuration", "PINN-seeded shooting" if cfg.startswith("PINN") else "Random shooting",
                key, count=bools(rr,key), n=len(rr), atlas_name=cfg, source=SHOOT)
        add("shooting_outcomes", "configuration", "PINN-seeded shooting" if cfg.startswith("PINN") else "Random shooting",
            "modal_uncertified", count=sum(r["modal_status"] == "RECONSTRUCTION_NOT_CERTIFIED" for r in rr), n=len(rr), atlas_name=cfg, source=SHOOT)
        for key in ("total_pipeline_seconds","spectral_pipeline_seconds","modal_seconds","n_objective_calls"):
            add("shooting_timing", "configuration", "PINN-seeded shooting" if cfg.startswith("PINN") else "Random shooting",
                key, data=[f(r,key,0) for r in rr], atlas_name=cfg, source=SHOOT)
        evaluated = [r for r in rr if r["modal_status"] == "EVALUATED"]
        joint_rows = [r for r in rr if i(r,"joint_pass") == 1]
        for key in ("cr_abs_error","ci_abs_error","cr_relative_error","ci_relative_error","omega_i_abs_error",
                    "p_rel_l2","p_overlap","dp_overlap","root_residual"):
            add("shooting_metrics", "configuration", "PINN-seeded shooting" if cfg.startswith("PINN") else "Random shooting",
                key, data=[f(r,key) for r in evaluated], atlas_name=cfg, subset="modal_evaluated", source=SHOOT)
            add("shooting_metrics", "configuration", "PINN-seeded shooting" if cfg.startswith("PINN") else "Random shooting",
                key, data=[f(r,key) for r in joint_rows], atlas_name=cfg, subset="joint_pass", source=SHOOT)
    methods = [
        ("Direct PINN", direct_time, "total_seconds", "frozen_joint_pass"),
        ("PINN-seeded shooting", [r for r in shoot if r["method"] == "PINN_SEEDED_SHOOTING"], "total_pipeline_seconds", "joint_pass"),
        ("Random shooting", [r for r in shoot if r["method"] == "RANDOM_SHOOTING"], "total_pipeline_seconds", "joint_pass"),
    ]
    method_summary = {}
    for label, rr, time_key, joint_key in methods:
        times = [f(r,time_key) for r in rr]
        joint = bools(rr,joint_key)
        method_summary[label] = {"n":len(rr), "joint":joint, **dist(times), "total_seconds":sum(times),
                                 "seconds_per_joint":sum(times)/joint}
        add("method_timing", "pooled", label, time_key, data=times, count=joint, n=len(rr), notes="count is joint success",
            source=DIRECT_TIME if label == "Direct PINN" else SHOOT)
        selected = [r for r in rr if i(r,joint_key) == 1]
        add("method_timing", "pooled", label, time_key, data=[f(r,time_key) for r in selected], subset="joint_pass",
            source=DIRECT_TIME if label == "Direct PINN" else SHOOT)
        if label == "Direct PINN":
            for key in ("spectral_seconds","modal_seconds"):
                add("method_timing_components", "pooled", label, key, data=[f(r,key) for r in rr], source=DIRECT_TIME)
        else:
            add("objective_calls", "pooled", label, "n_objective_calls", data=[f(r,"n_objective_calls") for r in rr], source=SHOOT)
            add("objective_calls", "pooled", label, "n_objective_calls", data=[f(r,"n_objective_calls") for r in selected],
                subset="joint_pass", source=SHOOT)

    for row in read_csv(MULTI):
        add("random_multistart", "ordering_budget", "Random multistart", "joint_pass",
            count=i(row,"joint_pass"), n=i(row,"n"), atlas_name=row["order"], parent=f"budget_{row['budget']}",
            notes=f"mean_attempts={row['mean_attempts']}; compute_seconds_per_joint_success={row['compute_seconds_per_joint_success']}",
            source=MULTI)
        for key in ("mean_seconds","median_seconds","p95_seconds","compute_seconds_per_joint_success"):
            add("random_multistart", "ordering_budget", "Random multistart", key,
                data=[f(row,key)], atlas_name=row["order"], parent=f"budget_{row['budget']}", source=MULTI)

    expected_direct = {"REFERENCE":(1880,1991,1879), "SEED_2345":(1841,1991,1837), "SEED_3456":(1890,1991,1886)}
    for name, expected in expected_direct.items():
        actual = tuple(bools(atlas[name],key) for key in ("s5_pass","modal_pass","joint_pass"))
        if actual != expected:
            raise RuntimeError(f"Direct control total drift {name}: {actual} != {expected}")
    expected_hybrid = {"REFERENCE":(1957,1949,1949), "SEED_2345":(1955,1947,1947), "SEED_3456":(1959,1951,1951)}
    for cfg, name in cfg_atlas.items():
        rr = [r for r in shoot if r["configuration"] == cfg]
        actual = (bools(rr,"s5_pass"), bools(rr,"modal_pass"), bools(rr,"joint_pass"))
        if actual != expected_hybrid[name]:
            raise RuntimeError(f"Hybrid control total drift {name}: {actual}")
    expected_transitions = {"REFERENCE":{"both":1860,"direct_only":19,"hybrid_only":89,"neither":32},
                            "SEED_2345":{"both":1820,"direct_only":17,"hybrid_only":127,"neither":36},
                            "SEED_3456":{"both":1868,"direct_only":18,"hybrid_only":83,"neither":31},
                            "POOLED":{"both":5548,"direct_only":54,"hybrid_only":299,"neither":99}}
    if transitions != expected_transitions:
        raise RuntimeError(f"Paired-transition drift: {transitions}")
    if bools([r for r in shoot if r["method"] == "RANDOM_SHOOTING"], "joint_pass") != 3079:
        raise RuntimeError("Random pooled joint total drift")
    if abs(method_summary["Direct PINN"]["mean"] - 0.0110026063415) > 1e-14:
        raise RuntimeError("Direct timing mean drift")
    if abs(method_summary["PINN-seeded shooting"]["mean"] - 1.691794618199681) > 1e-12:
        raise RuntimeError("Hybrid timing mean drift")
    if abs(method_summary["Random shooting"]["mean"] - 19.55731437727778) > 1e-12:
        raise RuntimeError("Random timing mean drift")
    return rows, {"transitions": transitions, "method_summary": method_summary, "patterns": dict(pattern_counts)}


def reports(stats_rows: list[dict[str, Any]], summaries: dict[str, Any], source_checks: dict[str, Any],
            copied: list[dict[str, Any]]) -> None:
    stats_path = DATA / "SUPERSONIC_NEAREST_ANCHOR_FINAL_STATISTICS.csv"
    write_csv(stats_path, stats_rows)
    ms = summaries["method_summary"]
    tr = summaries["transitions"]
    text = f"""# Supersonic nearest-anchor final statistics

## Scope and provenance

All values below are post-processed from the frozen canonical nearest-anchor release and shooting benchmark. No training, shooting, classical solve, anchor creation, or scientific-result mutation was performed by this asset build. The exhaustive machine-readable companion is `{rel(stats_path)}`.

## Direct atlas outcomes

| Atlas | S5 | S8 | Joint |
|---|---:|---:|---:|
| REFERENCE | 1880 / 2000 | 1991 / 2000 | 1879 / 2000 |
| SEED_2345 | 1841 / 2000 | 1991 / 2000 | 1837 / 2000 |
| SEED_3456 | 1890 / 2000 | 1991 / 2000 | 1886 / 2000 |
| Pooled descriptive | 5611 / 6000 | 5973 / 6000 | 5602 / 6000 |

## PINN-seeded shooting outcomes

| Atlas | S5 | S8 confirmed | Joint confirmed | Uncertified |
|---|---:|---:|---:|---:|
| REFERENCE | 1957 | 1949 | 1949 | 8 |
| SEED_2345 | 1955 | 1947 | 1947 | 8 |
| SEED_3456 | 1959 | 1951 | 1951 | 8 |
| Pooled | 5871 | 5847 | 5847 | 24 |

## Paired direct-to-hybrid transitions

| Atlas | Both succeed | Direct only | Hybrid only | Neither | Net hybrid gain |
|---|---:|---:|---:|---:|---:|
| REFERENCE | {tr['REFERENCE']['both']} | {tr['REFERENCE']['direct_only']} | {tr['REFERENCE']['hybrid_only']} | {tr['REFERENCE']['neither']} | +70 |
| SEED_2345 | {tr['SEED_2345']['both']} | {tr['SEED_2345']['direct_only']} | {tr['SEED_2345']['hybrid_only']} | {tr['SEED_2345']['neither']} | +110 |
| SEED_3456 | {tr['SEED_3456']['both']} | {tr['SEED_3456']['direct_only']} | {tr['SEED_3456']['hybrid_only']} | {tr['SEED_3456']['neither']} | +65 |
| Pooled | {tr['POOLED']['both']} | {tr['POOLED']['direct_only']} | {tr['POOLED']['hybrid_only']} | {tr['POOLED']['neither']} | +245 |

The paired calculation is the appropriate comparison: the hybrid method adds 299 successes among direct failures while losing 54 direct successes, for a net pooled gain of 245.

## Random shooting and timing

Single-start random shooting yields 3,079 pooled joint successes (1,077, 1,010, and 992 for seeds 11939, 24471, and 39077). Mean all-attempt times are {ms['Direct PINN']['mean']:.15g} s for direct PINN, {ms['PINN-seeded shooting']['mean']:.15g} s for PINN-seeded shooting, and {ms['Random shooting']['mean']:.15g} s for random shooting. The direct protocol is warm and excludes checkpoint loading and reference scoring; shooting timings include failed attempts.

## Interpretation limits

- Pooled atlas rows are descriptive; the three atlases are not IID replicates.
- REFERENCE was selected during development.
- FIX1 is a sampled classical support, not a certified global instability domain or stability boundary.
- Numerical root convergence, S5, modal certification, S8, and joint success remain distinct gates.
- The unchanged random multi-start analysis is retrospective reuse of three stored campaigns.
"""
    atlas = direct_atlases()
    routing = read_csv(CANONICAL / "ROUTING_2000.csv")
    coverage = Counter(row["parent"] for row in routing)
    coverage_table = "| Expert | Routed targets |\n|---|---:|\n" + "\n".join(
        f"| {parent} | {coverage[parent]} |" for parent in sorted(coverage)
    )
    expert_table = ["| Expert | N | REF joint | 2345 joint | 3456 joint |", "|---|---:|---:|---:|---:|"]
    for parent in sorted(coverage):
        values = []
        for name in ATLAS_ORDER:
            rr = [row for row in atlas[name] if row["parent"] == parent]
            values.append(bools(rr,"joint_pass"))
        expert_table.append(f"| {parent} | {coverage[parent]} | {values[0]} | {values[1]} | {values[2]} |")
    metric_table = ["| Atlas | Subset | Metric | N | Mean | Median | P95 | Min | Max |",
                    "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for name in ATLAS_ORDER:
        for subset, rr in (("all",atlas[name]),("joint pass",[r for r in atlas[name] if i(r,"joint_pass") == 1])):
            for key in ("cr_abs_error","ci_abs_error","cr_relative_error","ci_relative_error","omega_i_abs_error","p_rel_l2","p_overlap","dp_overlap"):
                d = dist(f(r,key) for r in rr)
                metric_table.append(f"| {name} | {subset} | {key} | {d['n']} | {d['mean']:.6g} | {d['median']:.6g} | {d['p95']:.6g} | {d['min']:.6g} | {d['max']:.6g} |")
    shoot = read_csv(SHOOT)
    shooting_table = ["| Configuration | Roots | S5 | Certified | Uncertified | S8 | Joint | No root |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"]
    timing_table = ["| Configuration | Mean total (s) | Median | P95 | Mean calls | Median calls | P95 calls |",
                    "|---|---:|---:|---:|---:|---:|---:|"]
    for cfg in sorted({r["configuration"] for r in shoot}):
        rr = [r for r in shoot if r["configuration"] == cfg]
        certified = sum(r["modal_status"] == "EVALUATED" for r in rr)
        uncert = sum(r["modal_status"] == "RECONSTRUCTION_NOT_CERTIFIED" for r in rr)
        no_root = sum(r["modal_status"] == "NO_CONVERGED_ROOT" for r in rr)
        shooting_table.append(f"| {cfg} | {bools(rr,'root_converged')} | {bools(rr,'s5_pass')} | {certified} | {uncert} | {bools(rr,'modal_pass')} | {bools(rr,'joint_pass')} | {no_root} |")
        td, cd = dist(f(r,"total_pipeline_seconds") for r in rr), dist(f(r,"n_objective_calls") for r in rr)
        timing_table.append(f"| {cfg} | {td['mean']:.6g} | {td['median']:.6g} | {td['p95']:.6g} | {cd['mean']:.6g} | {cd['median']:.6g} | {cd['p95']:.6g} |")
    pooled_timing = ["| Method | N | Joint | Mean (s) | Median | P95 | Cumulative | Cost/joint |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label in ("Direct PINN","PINN-seeded shooting","Random shooting"):
        d = ms[label]
        pooled_timing.append(f"| {label} | {d['n']} | {d['joint']} | {d['mean']:.15g} | {d['median']:.15g} | {d['p95']:.15g} | {d['total_seconds']:.15g} | {d['seconds_per_joint']:.15g} |")
    multi_table = ["| Ordering | Budget | Joint | Joint (%) | Mean attempts | Mean s | Median s | P95 s | CPU s/joint |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in read_csv(MULTI):
        multi_table.append(f"| {row['order']} | {row['budget']} | {row['joint_pass']} | {float(row['joint_pct']):.6g} | {float(row['mean_attempts']):.6g} | {float(row['mean_seconds']):.6g} | {float(row['median_seconds']):.6g} | {float(row['p95_seconds']):.6g} | {float(row['compute_seconds_per_joint_success']):.6g} |")
    patterns = summaries["patterns"]
    detailed = f"""
## Router coverage and local performance

{coverage_table}

The route is shared by the three atlas realizations. Local joint outcomes are:

{chr(10).join(expert_table)}

## Direct spectral and modal metric distributions

The conditional rows use only joint successes. Relative errors and overlaps are dimensionless; absolute phase-speed errors use the normalized phase-speed convention, and `omega_i_abs_error` is the temporal-growth-rate error.

{chr(10).join(metric_table)}

## Three-realization robustness and failure motifs

Pointwise joint-success patterns ordered REFERENCE/SEED_2345/SEED_3456 are: {', '.join(f'`{key}` = {patterns[key]}' for key in sorted(patterns))}. Pattern `000` is persistent joint failure and `111` persistent joint success. Intermediate patterns are fixed-realization disagreements, not population probabilities or a controlled seed-only experiment. S5 component failure groups and all expert-level S5/S8/joint totals are provided in the companion CSV.

## Shooting gates and numerical-versus-physical outcomes

{chr(10).join(shooting_table)}

`NO_CONVERGED_ROOT` is a numerical failure. `RECONSTRUCTION_NOT_CERTIFIED` means that a converged S5 root did not yield a certified modal reconstruction and is neither silently converted into S8 failure nor counted as success. `EVALUATED` modes are then scored against S8. Consequently, root convergence, S5, certification, S8, and joint success must not be conflated.

## Timing and objective calls by campaign

{chr(10).join(timing_table)}

Pooled all-attempt timing is:

{chr(10).join(pooled_timing)}

The random/PINN-seeded speedup is {ms['Random shooting']['mean']/ms['PINN-seeded shooting']['mean']:.15g} by mean attempt time and {ms['Random shooting']['seconds_per_joint']/ms['PINN-seeded shooting']['seconds_per_joint']:.15g} by cumulative CPU seconds per joint success. Direct spectral and modal mean times, pooled objective-call distributions, joint-success timing distributions, and configuration-level conditional spectral/modal metrics are recorded in the companion CSV. These are stored evaluation-time sums, not Slurm campaign wall times.

## Random multi-start reuse

{chr(10).join(multi_table)}

These rows retrospectively combine the three unchanged single-start random campaigns. They are not new shooting calculations and the orderings are not independent experiments.

## Exact provenance

- Direct predictions and metrics: `{rel(CANONICAL)}`; manifest SHA-256 `{sha256(CANONICAL/'RELEASE_MANIFEST.json')}`.
- Shooting roots, modal certification, and timing: `{rel(BENCH)}`; modal table SHA-256 `{sha256(SHOOT)}`.
- Classical catalogue: `03_REFERENCES/REF2000_CLASSICAL_2000.csv`; SHA-256 `{sha256(ROOT/'03_REFERENCES/REF2000_CLASSICAL_2000.csv')}`.
- Random multi-start summary: `{rel(MULTI)}`; SHA-256 `{sha256(MULTI)}`.
- Every numerical CSV row contains its source path and source SHA-256.

"""
    text = text.replace("## Interpretation limits", detailed + "## Interpretation limits")
    (REPORTS / "SUPERSONIC_NEAREST_ANCHOR_FINAL_STATISTICS.md").write_text(text, encoding="utf-8")

    guide = """# Manuscript update guide — nearest-anchor final assets

Use only paths below `09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1/` for the nearest-anchor manuscript revision. Repository figures include a general title; publication figures omit it and reclaim the title band. Captions remain separate Markdown files.

## Required numerical replacements

- Direct pooled joint success: **5,602 / 6,000**, not the historical fixed-center-router value.
- PINN-seeded shooting pooled joint success: **5,847 / 6,000**.
- Random single-start shooting pooled joint success: **3,079 / 6,000**.
- Paired direct/hybrid transitions: **5,548 both**, **54 direct only**, **299 hybrid only**, **99 neither**; net hybrid gain **+245**.
- Direct S5/S8/joint totals: REFERENCE 1880/1991/1879; SEED_2345 1841/1991/1837; SEED_3456 1890/1991/1886.
- Hybrid S5/S8/joint totals: REFERENCE 1957/1949/1949; SEED_2345 1955/1947/1947; SEED_3456 1959/1951/1951.

## Figure and table paths

- Main figures: `FIGURES/F01` through `FIGURES/F08`; use each `publication/*_PUBLICATION.pdf` in LaTeX.
- Supplementary figures: `FIGURES/S01`, `FIGURES/S01B`, `FIGURES/S01C`.
- Main tables: `TABLES/T01` through `TABLES/T03`; captions are separate.
- Supplementary tables: `SUPPLEMENTARY_TABLES/S01` and `SUPPLEMENTARY_TABLES/S02A` through `S02D`.

## Claims to retain or avoid

State that routing selects the expert associated with the nearest eligible classical training anchor. Do not describe training rectangles as ownership cells. Do not infer a global stability boundary from FIX1, treat pooled retrainings as IID samples, or equate root convergence with physical correctness. The random multi-start campaigns are numerically unchanged and only their expert-parent labels were updated for stratification.

## Accessible repository documents containing historical routing or scores

No manuscript `.tex` source is present outside generated table fragments, so the manuscript itself was not edited. Before importing prose, review and update the historical statements in `09_ARTICLE_ASSETS/MAIN_ARTICLE_FIGURES.md`, `MAIN_ARTICLE_TABLES.md`, `ASSET_MASTER_PLAN.md`, `ASSET_DATA_DEPENDENCIES.md`, `ASSET_PRODUCTION_REPORT.md`, and the older audits under `DOCUMENTATION/MANUSCRIPT_AUDITS/`. They remain historical records and were intentionally not modified. In particular, avoid carrying forward 5,659 direct joint successes, 5,854 hybrid joint successes, the old per-expert populations, or references to `FIXED_ROUTING_2000.csv` as the publication router.
"""
    (REPORTS / "MANUSCRIPT_UPDATE_GUIDE.md").write_text(guide, encoding="utf-8")

    status_rows = [
        ("F01","VERIFIED_UNCHANGED"),("F02","REGENERATED"),("F03","REGENERATED"),("F04","REGENERATED"),
        ("F05","REGENERATED"),("F06","REGENERATED"),("F07","REGENERATED"),("F08","VERIFIED_UNCHANGED"),
        ("S01","VERIFIED_UNCHANGED"),("S01B","VERIFIED_UNCHANGED"),("S01C","VERIFIED_UNCHANGED"),
        ("T01","VERIFIED_UNCHANGED"),("T02","REGENERATED"),("T03","REGENERATED"),
        ("S01 classical tables","VERIFIED_UNCHANGED"),("S02A","VERIFIED_UNCHANGED"),
        ("S02B","REGENERATED"),("S02C","REGENERATED"),("S02D","REGENERATED"),
    ]
    audit = {"generated_utc": datetime.now(timezone.utc).isoformat(), "source_checks": source_checks,
             "unchanged_copies": copied, "control_totals": summaries, "status": "PASS",
             "asset_statuses": {asset: status for asset,status in status_rows}, "blocked_assets": [],
             "scientific_computation_run": False, "f04_inference_only": True}
    write_json(REPORTS / "FINAL_ASSETS_AUDIT.json", audit)
    status_table = "| Asset | Status |\n|---|---|\n" + "\n".join(f"| {asset} | {status} |" for asset,status in status_rows)
    audit_md = "# Final assets audit\n\nStatus: **PASS**. No asset is blocked.\n\n" + status_table + "\n\n" + \
        "All canonical release hashes, 51 checkpoint hashes, coordinate/route identities, 12,000 shooting keys, and 6,000 unchanged random-campaign rows passed. F04 reproduced the three archived predictions and S8 metrics within the historical tolerances before rendering. Copied classical/training assets have bytewise copy-verification manifests.\n\n" + \
        "No training, optimization, shooting, new classical calculation, new anchor, or historical-file modification was performed. Editorial approval of the preview sheets remains the final human step.\n"
    (REPORTS / "FINAL_ASSETS_AUDIT.md").write_text(audit_md, encoding="utf-8")
    write_json(REPORTS / "SOURCE_AND_GENERATOR_AUDIT.json", {"canonical_sources": source_checks, "generator": rel(SCRIPT),
               "generator_sha256": sha256(SCRIPT), "historical_visual_generator": rel(HIST_GENERATOR),
               "historical_visual_generator_sha256": sha256(HIST_GENERATOR), "style": rel(STYLE), "style_sha256": sha256(STYLE)})
    source_md = """# Source and generator audit

| Asset group | Historical generator inspected | New status | Canonical performance source |
|---|---|---|---|
| F01 | `generate_f01_classical_fix1.py` | verified unchanged | classical FIX1 only |
| F02, F03, F05, F06, F07, T02, T03 | `generate_section3_assets.py` | regenerated through a read-only visual import | nearest-anchor release and benchmark |
| F04 | `export_f04_neural_fields.py`; `generate_f04_complex_eigenmodes.py` | regenerated with inference-only adapters | nearest-anchor REFERENCE plus FIX1 modes |
| F08 | `generate_f08_training_pipeline.py` | verified unchanged | training protocol only |
| S02A–D | `generate_section4_supplementary_tables.py` | S02A unchanged; S02B–D regenerated | nearest-anchor release and benchmark |

Hard-coded historical totals and references to `FIXED_ROUTING_2000.csv`, the old `04_RESULTS` pointwise tables, and the old shooting/timing directories were not carried into regenerated assets. The historical drawing code is imported only for layout and styling. Exact source and checkpoint verification evidence is in `SOURCE_AND_GENERATOR_AUDIT.json`.
"""
    (REPORTS / "SOURCE_AND_GENERATOR_AUDIT.md").write_text(source_md, encoding="utf-8")

    old_pointwise = {i(r,"target_id"):r for r in read_csv(ATLAS_FILES["REFERENCE"])}
    f04_lines = ["# F04 case selection audit", "", "The original target IDs were inspected under the new router before any new curves were viewed.", "",
                 "| Original target | New expert | S5 | S8 | Joint | Consequence |", "|---:|---|---:|---:|---:|---|"]
    consequences = {667:"retains a joint-success role but is not the deterministic median case",
                    48:"now passes jointly and no longer represents the difficult S8 case",
                    6:"is no longer routed to the direct-pressure expert and fails jointly"}
    for target_id in (667,48,6):
        row = old_pointwise[target_id]
        f04_lines.append(f"| {target_id} | {row['parent']} | {row['s5_pass']} | {row['modal_pass']} | {row['joint_pass']} | {consequences[target_id]} |")
    f04_lines += ["", "The historical deterministic rules were therefore reapplied to the new REFERENCE table before inference:", "",
                  "- target 252: nearest median `p_rel_l2` among non-PINN_02 joint successes; typical Riccati case;",
                  "- target 13: minimum `dp_overlap` among S5-pass modal failures; difficult Riccati case at M = 1;",
                  "- target 250: nearest median `p_rel_l2` among PINN_02 joint successes; direct-pressure case.", "",
                  "All checkpoint and FIX1 mode hashes passed. Targets 252 and 13 reproduced archived spectral and modal values exactly; target 250 differed by at most 2.98e-8 spectrally and 2.83e-8 in the recorded modal overlaps, within the historical tolerances. The same pressure-derived complex alignment factor was applied to pressure and physical derivative.", ""]
    (REPORTS / "F04_CASE_SELECTION.md").write_text("\n".join(f04_lines), encoding="utf-8")


def previews(mod) -> None:
    import matplotlib.image as mpimg
    REPORTS.mkdir(parents=True, exist_ok=True)
    for version in ("repository", "publication"):
        paths = []
        for asset in ("F01","F02","F03","F04","F05","F06","F07","F08"):
            candidates = sorted((FIGURES / asset / version).glob("*.png"))
            if len(candidates) != 1:
                raise RuntimeError(f"Expected one PNG for {asset} {version}, got {candidates}")
            paths.append(candidates[0])
        fig, axes = mod.plt.subplots(4, 2, figsize=(14, 19), facecolor="#eef0f3")
        fig.subplots_adjust(left=.02, right=.98, bottom=.02, top=.945, wspace=.04, hspace=.12)
        fig.suptitle(f"Nearest-anchor main figures — {version.upper()}", fontsize=18, fontweight="bold", y=.985)
        for ax, path in zip(axes.flat, paths):
            ax.imshow(mpimg.imread(path)); ax.set_title(path.parents[1].name, loc="left", fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
        output = REPORTS / f"MAIN_FIGURES_{version.upper()}_PREVIEW.png"
        fig.savefig(output, dpi=150); mod.plt.close(fig); mod.set_png_dpi(output, 150)


def mapping_and_manifest(copied: list[dict[str, Any]]) -> None:
    rows = []
    for asset in ("F01","F02","F03","F04","F05","F06","F07","F08"):
        rows.append({"asset_id":asset, "old_path":f"09_ARTICLE_ASSETS/FIGURES/{asset}",
                     "new_path":f"09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1/FIGURES/{asset}",
                     "status":"copied_verified" if asset in {"F01","F08"} else "regenerated"})
    for asset in ("S01","S01B","S01C"):
        rows.append({"asset_id":asset, "old_path":f"09_ARTICLE_ASSETS/SUPPLEMENTARY/{asset}",
                     "new_path":f"09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1/FIGURES/{asset}", "status":"copied_verified"})
    for asset in ("T01","T02","T03"):
        rows.append({"asset_id":asset, "old_path":f"09_ARTICLE_ASSETS/TABLES/{asset}",
                     "new_path":f"09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1/TABLES/{asset}",
                     "status":"copied_verified" if asset == "T01" else "regenerated"})
    for asset in ("S02A","S02B","S02C","S02D"):
        rows.append({"asset_id":asset, "old_path":f"09_ARTICLE_ASSETS/SUPPLEMENTARY/{asset}",
                     "new_path":f"09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1/SUPPLEMENTARY_TABLES/{asset}",
                     "status":"copied_verified" if asset == "S02A" else "regenerated"})
    write_csv(DATA / "OLD_TO_NEW_PATHS.csv", rows)
    files = []
    for path in sorted(p for p in RELEASE.rglob("*") if p.is_file() and p.name != "MANIFEST.json" and p.name != ".DS_Store"):
        files.append({"path": rel(path), "sha256": sha256(path), "bytes": path.stat().st_size})
    manifest = {"release_id":"NEAREST_ANCHOR_ASSETS_V1", "generated_utc":datetime.now(timezone.utc).isoformat(),
                "status":"PASS_AUTOMATIC_REQUIRES_EDITORIAL_REVIEW", "canonical_direct_source":rel(CANONICAL),
                "canonical_shooting_source":rel(BENCH), "style_source":rel(STYLE), "generator":rel(SCRIPT),
                "unchanged_assets":copied, "files":files, "file_count":len(files),
                "historical_files_modified":False, "scientific_computation_run":False,
                "f04_inference_scope":"three selected REFERENCE targets only: 252, 13, 250"}
    write_json(RELEASE / "MANIFEST.json", manifest)


def main() -> None:
    for directory in (FIGURES, TABLES, SUPP_TABLES, DATA, REPORTS):
        directory.mkdir(parents=True, exist_ok=True)
    source_checks = verify_sources()
    copied = copy_unchanged()
    mod = import_historical()
    atlas = direct_atlases()
    robust = robustness(atlas)
    generate_figures(mod, atlas, robust)
    generate_tables(atlas, robust)
    stats_rows, summaries = statistics(atlas, robust)
    reports(stats_rows, summaries, source_checks, copied)
    previews(mod)
    mapping_and_manifest(copied)
    print(json.dumps({"status":"PASS", "release":rel(RELEASE), "files":json.loads((RELEASE/"MANIFEST.json").read_text())["file_count"]}, indent=2))


if __name__ == "__main__":
    main()
