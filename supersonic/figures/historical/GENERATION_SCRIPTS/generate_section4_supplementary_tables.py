#!/usr/bin/env python3
"""Generate Section-4 supplementary tables from frozen CSV/JSON artefacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "09_ARTICLE_ASSETS/SUPPLEMENTARY"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latex_escape(value: object) -> str:
    text = "" if pd.isna(value) else (f"{value:.6g}" if isinstance(value, float) else str(value))
    for old, new in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"),
                     ("&", r"\&"), ("#", r"\#"), ("$", r"\$"),
                     ("{", r"\{"), ("}", r"\}")):
        text = text.replace(old, new)
    return text


def to_longtable(frame: pd.DataFrame) -> str:
    cols = "l" * len(frame.columns)
    lines = [rf"\begin{{longtable}}{{{cols}}}", r"\toprule",
             " & ".join(latex_escape(c) for c in frame.columns) + r" \\", r"\midrule",
             r"\endfirsthead", r"\toprule",
             " & ".join(latex_escape(c) for c in frame.columns) + r" \\", r"\midrule",
             r"\endhead"]
    for row in frame.itertuples(index=False, name=None):
        lines.append(" & ".join(latex_escape(v) for v in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{longtable}", ""])
    return "\n".join(lines)


def write_asset(asset_id: str, title: str, caption: str, limitations: list[str],
                frame: pd.DataFrame, sources: list[Path]) -> None:
    target = OUT / asset_id
    target.mkdir(parents=True, exist_ok=True)
    csv_path = target / f"{asset_id}_DATA.csv"
    tex_path = target / f"{asset_id}_DATA.tex"
    frame.to_csv(csv_path, index=False)
    tex_path.write_text(to_longtable(frame), encoding="utf-8")
    (target / f"{asset_id}_CAPTION.md").write_text(
        f"# {asset_id} caption\n\n{caption}\n\n## Interpretation limits\n\n" +
        "\n".join(f"- {item}" for item in limitations) + "\n", encoding="utf-8")
    manifest = {
        "asset_id": asset_id,
        "title": title,
        "status": "GENERATED_FROM_FROZEN_RESULTS_REQUIRES_EDITORIAL_REVIEW",
        "generation_kind": "TABULAR_POSTPROCESSING_ONLY",
        "generator": str(Path(__file__).relative_to(ROOT)),
        "sources": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in sources],
        "outputs": [
            {"path": str(csv_path.relative_to(ROOT)), "sha256": sha(csv_path), "format": "CSV"},
            {"path": str(tex_path.relative_to(ROOT)), "sha256": sha(tex_path), "format": "LATEX"},
        ],
        "caption_path": str((target / f"{asset_id}_CAPTION.md").relative_to(ROOT)),
        "limitations": limitations,
        "scientific_computation_run": False,
    }
    (target / f"{asset_id}_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


registry_path = ROOT / "06_MANIFESTS/MODEL_REGISTRY.csv"
registry = pd.read_csv(registry_path)
ref = registry.loc[registry.atlas.eq("REFERENCE")].copy()
ref["representation"] = ref.parent.map(lambda x: "direct p,p_y" if x == "PINN_02" else "Riccati kappa,q,logA")
hyper = ref[["parent", "candidate", "mach_min", "mach_max", "alpha_min", "alpha_max",
             "representation", "spectral_width", "spectral_depth", "modal_width", "modal_depth",
             "mode_experts", "n_frequencies", "n_spectral_anchors", "n_modal_anchors", "seed",
             "schedule_status", "checkpoint_sha256"]]
write_asset(
    "S02A", "Selected expert hyperparameters",
    "Architecture, local domains, complete classical-supervision budgets, seeds, schedule status, and checkpoint identities for the 17 experts in the development-selected REFERENCE atlas.",
    ["PINN_02 uses the active direct representation, despite generic Riccati field names retained by the registry.",
     "The exact historical schedules of PINN_02 and PINN_16 are not fully recovered."],
    hyper, [registry_path])

atlas_paths = {a: ROOT / f"04_RESULTS/{a}/POINTWISE_FIX1_2000.csv"
               for a in ("REFERENCE", "SEED_2345", "SEED_3456")}
parts = []
for atlas, path in atlas_paths.items():
    d = pd.read_csv(path)
    g = d.groupby("parent").agg(n=("target_id", "size"), S5=("s5_pass", "sum"),
                                     S8=("modal_pass", "sum"), joint=("joint_pass", "sum")).reset_index()
    g.insert(0, "atlas", atlas)
    g["S5_pct"] = 100 * g.S5 / g.n
    g["S8_pct"] = 100 * g.S8 / g.n
    g["joint_pct"] = 100 * g.joint / g.n
    parts.append(g)
expert = pd.concat(parts, ignore_index=True)
write_asset(
    "S02B", "Direct results by expert and atlas",
    "Spectral S5, modal S8, and joint outcomes for every routed expert in the three atlas realizations on the same 2,000 FIX1 coordinates.",
    ["REFERENCE was selected during development.", "The three atlases are not IID.",
     "Percentages have unequal expert-specific denominators."], expert, list(atlas_paths.values()))

rob_path = ROOT / "04_RESULTS/ROBUSTNESS/POINTWISE_SEED_COMPARISON_2000.csv"
rob = pd.read_csv(rob_path)
rob["pattern"] = rob.reference_joint.astype(str) + rob.seed2345_joint.astype(str) + rob.seed3456_joint.astype(str)
robust = rob.groupby(["parent", "pattern"]).size().unstack(fill_value=0).reindex(columns=list("000 001 010 011 100 101 110 111".split()), fill_value=0).reset_index()
den = rob.groupby("parent").size().rename("n").reset_index()
robust = den.merge(robust, on="parent")
write_asset(
    "S02C", "Three-atlas pointwise robustness patterns",
    "Counts of the eight joint-success patterns ordered as REFERENCE, SEED_2345, and SEED_3456, grouped by the fixed routed expert.",
    ["Pattern 111 means success in all three atlases; 000 means failure in all three.",
     "Patterns quantify these three fixed realizations and do not estimate population probabilities."],
    robust, [rob_path])

shoot_path = ROOT / "07_SHOOTING_BENCHMARK/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv"
shoot = pd.read_csv(shoot_path)
shooting = shoot.groupby("configuration").agg(
    attempts=("target_id", "size"), roots=("root_converged", "sum"), S5=("s5_pass", "sum"),
    modal_certified=("modal_status", lambda x: (x == "EVALUATED").sum()),
    S8=("modal_pass", "sum"), joint=("joint_pass", "sum"),
    modal_uncertified=("modal_status", lambda x: (x == "RECONSTRUCTION_NOT_CERTIFIED").sum()),
    no_root=("modal_status", lambda x: (x == "NO_CONVERGED_ROOT").sum()),
    mean_total_s=("total_pipeline_seconds", "mean"), median_total_s=("total_pipeline_seconds", "median"),
    mean_calls=("n_objective_calls", "mean")).reset_index()
write_asset(
    "S02D", "Detailed single-start shooting outcomes",
    "Numerical convergence, S5, modal certification, S8, joint success, timing, and residual-evaluation counts for the six frozen single-start shooting campaigns.",
    ["The 38 uncertified reconstructions are not classified as physically incorrect.",
     "Reference values were used only for scoring, not root selection.",
     "All-attempt timing includes failures; total time adds stored spectral and modal components."],
    shooting, [shoot_path])

print("generated S02A, S02B, S02C, S02D")
