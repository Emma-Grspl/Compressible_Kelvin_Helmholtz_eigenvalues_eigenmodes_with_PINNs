#!/usr/bin/env python3
"""Build the editorial figure-selection table from the frozen asset catalogue."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CATALOGUE = ROOT / "assets/full/ASSET_CATALOG.csv"
OUTPUT = ROOT / "manuscript/FIGURE_SELECTION.csv"


TITLES = {
    "GEN-01": "Training and evaluation protocols for P1, P2, and P3",
    "GEN-02": "Scientific workflow from P0 classical references to P4 method comparison",
    "GEN-03": "Subsonic Kelvin-Helmholtz geometry and normalized variables",
    "P0-01": "Classical spectral landscape on the sealed TEST set",
    "P0-02": "Representative classical eigenmode at T2000_0000",
    "P0-03": "Empirical R0/R1/R2 refinement-error maps",
    "P0-04": "Local continuity of the classical sealed-TEST references",
    "P0-05": "Empirical refinement-estimate distributions",
    "P0-06": "Classical-reference quality summary",
    "P0-07": "Comparison with digitized Blumen reference data",
    "P0-08": "Gallery of representative classical modes",
    "P1-01": "P1 fixed-point seed sensitivity and checkpoint selection",
    "P1-02": "Independent P1 modal errors at selected checkpoints",
    "P1-03": "Frozen P1 physics and matching diagnostics",
    "P1-04": "P1 PINN and classical modal-profile comparison",
    "P1-05": "Selected P1/P2 checkpoint summary",
    "P1-06": "P1 training histories for five physics-only seeds",
    "P2-01": "P2 physics-only and hybrid spectral branches",
    "P2-02": "P2 independent spectral and modal error maps",
    "P2-03": "P2 spectral-prediction variability across five seeds",
    "P2-04": "P2 physics-only and hybrid error distributions",
    "P2-05": "Paired effect of classical-anchor supervision by seed",
    "P2-06": "Representative P2 modal-profile comparisons",
    "P2-07": "P2 optimization histories",
    "P3-01": "P3 atlas coverage and sealed-TEST error maps",
    "P3-02": "P3 modal comparisons for the three expert families",
    "P3-03": "P3 sealed-TEST performance summary",
    "P3-04": "P3 atlas routing support and checkpoint-selection distribution",
    "P3-05": "Catalogue of the 50 P3 experts",
    "P3-06": "P3 sealed-TEST error distributions by historical joint status",
    "P3-07": "Catalogue of the 16 P3 joint failures",
    "P3-08": "P3 post-training anchor-budget ablation",
    "P3-09": "P3 inter-seed reproducibility",
    "P3-10": "P3 expert-interface continuity",
    "P3-11": "P3 spectral cuts near the neutral boundary",
    "P3-12": "P3 expert-training diagnostics",
    "P3-13": "P3 physics residuals on an independent Sobol set",
    "P4-01": "P4 method success and spectral-error comparison",
    "P4-02": "P4 method-success summary",
    "P4-03": "P4 pointwise spectral-error maps",
    "P4-04": "P4 frozen rescoring transitions",
    "P4-05": "Paired P4 comparison of direct PINN and PINN-seeded shooting",
    "P4-06": "P4 classification-robustness table",
    "P4-07": "P4 cost-accuracy comparison",
    "P4-08": "P4 budget and seed variability",
    "SHOW-01": "How the P3 atlas routes a sealed TEST point",
    "SHOW-02": "Validated results at a glance",
    "SHOW-03": "Learning subsonic Kelvin-Helmholtz instability",
    "SHOW-04": "Scientific-figure thumbnail set",
    "SHOW-05": "Scientific workflow and validated results overview",
}


MAIN = {
    "GEN-01", "P0-01", "P1-01", "P2-01", "P3-01", "P3-02", "P3-04",
    "P4-01", "P4-04",
}
SUPPLEMENTARY = {
    "P0-02", "P0-03", "P0-04", "P0-05", "P0-06", "P0-07",
    "P1-02", "P1-03", "P1-05", "P1-06",
    "P2-02", "P2-03", "P2-04", "P2-05",
    "P3-03", "P3-05", "P3-06", "P3-07", "P3-08",
    "P4-02", "P4-03", "P4-05", "P4-06", "P4-08",
}
SHOWCASE_ONLY = {"GEN-02", "SHOW-01", "SHOW-02", "SHOW-03", "SHOW-04", "SHOW-05"}

BLOCKED = {"GEN-03", "P0-08", "P3-09", "P3-11", "P4-07"}
SCIENTIFIC_REVIEW = {"P1-04", "P2-06", "P2-07", "P3-10", "P3-12", "P3-13"}
VISUAL_REVISION = {"GEN-01", "P0-03", "P1-06", "P2-02", "P3-01", "P3-02", "P4-01"}


OVERLAPS = {
    "GEN-01": "GEN-02 and SHOW-05 summarize the same P0-P4 narrative at lower scientific detail.",
    "GEN-02": "SHOW-03 and SHOW-05; retain only for repository communication.",
    "P0-01": "P3-01 reuses the same parameter domain but adds atlas coverage and prediction errors.",
    "P0-02": "P3-02 also presents modal shapes; P0-02 is the classical baseline only.",
    "P0-03": "P0-05 summarizes the same refinement export as distributions.",
    "P0-04": "P3-10 would address expert-interface continuity rather than classical-solver continuity.",
    "P0-05": "P0-03 maps the same refinement evidence spatially.",
    "P0-07": "P0-01 maps the frozen classical TEST set; P0-07 instead validates the classical branch against digitized literature contours.",
    "P1-01": "P1-06 provides training trajectories; P1-01 is the compact selected-checkpoint result.",
    "P1-02": "P1-03 separates modal fidelity from physics residuals.",
    "P1-03": "P1-02 reports modal errors from the independent audit.",
    "P1-05": "Summarizes numerical evidence shown graphically in P1-01, P1-02, P2-01, and P2-02.",
    "P1-06": "P1-01 is the non-redundant main-text summary.",
    "P2-01": "P2-03 summarizes the same branches as median and min-max seed bands.",
    "P2-02": "P2-04 summarizes the same error table as ECDFs.",
    "P2-03": "P2-01 exposes individual seed curves and anchor locations.",
    "P2-04": "P2-02 preserves alpha-by-seed localization.",
    "P2-05": "P2-01 shows branch-level effects; P2-05 isolates paired per-seed changes.",
    "P3-01": "P3-04 explains routing; P3-06 gives complete one-dimensional error distributions.",
    "P3-02": "P0-02 is the classical-only modal baseline.",
    "P3-03": "P3-01 and P3-06 visualize the aggregate and distributional evidence.",
    "P3-04": "SHOW-01 is a simplified web explainer, not a manuscript substitute.",
    "P3-06": "P3-01 localizes errors in parameter space.",
    "P3-08": "P4-08 concerns method-comparison budgets and seeds, not atlas-training anchors.",
    "P4-01": "P4-03 maps errors; P4-05 provides paired direct-versus-seeded detail; P4-08 expands budget/seed variability.",
    "P4-02": "P4-01 already displays the method-level success counts graphically.",
    "P4-03": "P4-01 provides aggregate ECDF and success summaries.",
    "P4-04": "P4-06 supplies the corresponding 21-configuration transition table.",
    "P4-05": "P4-01 gives the aggregate comparison without pairing.",
    "P4-06": "P4-04 is the visual summary of the 834 promotions.",
    "P4-08": "P4-01 includes a compact budget/seed panel.",
    "SHOW-01": "P3-04 is the scientific manuscript routing figure.",
    "SHOW-02": "SHOW-05 combines selected scientific panels with headline results.",
    "SHOW-03": "GEN-02 is the more detailed workflow graphic.",
    "SHOW-04": "Derived web previews of existing main figures; never cite as scientific evidence.",
    "SHOW-05": "Derived from GEN-01, P1-01, P3-01, and P4-01.",
}


def proposed_status(asset_id: str) -> str:
    if asset_id in MAIN:
        return "MAIN"
    if asset_id in SUPPLEMENTARY:
        return "SUPPLEMENTARY"
    if asset_id in SHOWCASE_ONLY:
        return "SHOWCASE_ONLY"
    return "NEEDS_REVIEW"


def review_class(asset_id: str) -> str:
    if asset_id in BLOCKED:
        return "BLOCKED"
    if asset_id in SCIENTIFIC_REVIEW:
        return "NEEDS_SCIENTIFIC_REVIEW"
    if asset_id in VISUAL_REVISION:
        return "NEEDS_VISUAL_REVISION"
    return "ACCEPTED_FOR_REVIEW"


def quality(asset_id: str, row: dict[str, str]) -> str:
    classification = review_class(asset_id)
    if classification == "BLOCKED":
        return "No canonical visual/table file is currently present; content cannot be visually accepted."
    if classification == "NEEDS_SCIENTIFIC_REVIEW":
        return "Canonical output is absent or not scientifically cleared; no substitute visualization was accepted."
    if classification == "NEEDS_VISUAL_REVISION":
        return "Rendered without clipping and with English labels; dense annotations require a final-size manuscript proof."
    if row["asset_type"] == "table":
        return "Structured table asset; content is source-backed, but final journal typography remains pending."
    if row["scope"] == "showcase":
        return "PNG/SVG inspected at repository scale; clear, lightweight, and suitable for GitHub review."
    return "PDF and PNG inspected; no clipping or corrupted glyphs; English labels and scientific color charter retained."


def adaptation(asset_id: str) -> str:
    classification = review_class(asset_id)
    if asset_id == "P0-07":
        return "Use the title-free article variant; retain the explicit limitation that digitization error bars could not be calibrated, and obtain author approval before manuscript placement."
    if asset_id == "P4-07":
        return "Obtain homogeneous end-to-end timings on comparable hardware before plotting cost versus accuracy."
    if asset_id in {"GEN-03", "P0-08", "P3-09", "P3-11"}:
        return "Generate the planned canonical asset only after source choice and scientific scope are confirmed."
    if classification == "NEEDS_SCIENTIFIC_REVIEW":
        return "Resolve the catalogue limitation and obtain scientific review before creating or selecting a final figure."
    if classification == "NEEDS_VISUAL_REVISION":
        return "At the later manuscript-export stage, remove the title and enlarge dense labels after fixing the target column width."
    if proposed_status(asset_id) == "SHOWCASE_ONLY":
        return "Keep the existing title and web dimensions; do not promote to manuscript evidence."
    return "At the later manuscript-export stage, make a title-free copy and verify 12-14 pt labels at final journal size."


def rationale(asset_id: str, row: dict[str, str]) -> str:
    status = proposed_status(asset_id)
    if status == "MAIN":
        return f"Advances the P0-P4 main narrative by answering: {row['question_answered']}"
    if status == "SUPPLEMENTARY":
        return f"Preserves validation or reproducibility detail without interrupting the main narrative: {row['question_answered']}"
    if status == "SHOWCASE_ONLY":
        return "Designed for repository orientation and communication, not for primary scientific evidence."
    return f"Placement is deferred because the catalogue status or underlying evidence is not publication-ready: {row['limitations']}"


def resolved_path(row: dict[str, str]) -> tuple[str, str]:
    base = Path(row["canonical_path"])
    candidates = [base]
    if not base.suffix:
        if "table" in row["asset_type"]:
            candidates.append(Path(f"{base}.csv"))
        elif row["scope"] == "showcase":
            candidates.append(Path(f"{base}.png"))
        else:
            candidates.append(Path(f"{base}.pdf"))
    for candidate in candidates:
        if (ROOT / candidate).exists():
            return candidate.as_posix(), "PRESENT"
    return base.as_posix(), "PLANNED_OR_BLOCKED_FILE_ABSENT"


def main() -> None:
    with CATALOGUE.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 50:
        raise SystemExit(f"Expected 50 catalogue rows, found {len(rows)}")

    fields = [
        "asset_id", "scientific_title", "canonical_path", "path_state", "section", "proposed_status",
        "review_classification", "scientific_result", "editorial_rationale", "exact_sources",
        "reproducible_script", "overlaps", "observed_visual_quality",
        "future_manuscript_adaptations", "catalog_status",
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            asset_id = row["asset_id"]
            path, path_state = resolved_path(row)
            writer.writerow({
                "asset_id": asset_id,
                "scientific_title": TITLES[asset_id],
                "canonical_path": path,
                "path_state": path_state,
                "section": row["scientific_part"],
                "proposed_status": proposed_status(asset_id),
                "review_classification": review_class(asset_id),
                "scientific_result": row["scientific_objective"],
                "editorial_rationale": rationale(asset_id, row),
                "exact_sources": row["exact_sources"],
                "reproducible_script": row["generator_script"],
                "overlaps": OVERLAPS.get(asset_id, "No material overlap identified beyond shared frozen source tables."),
                "observed_visual_quality": quality(asset_id, row),
                "future_manuscript_adaptations": adaptation(asset_id),
                "catalog_status": row["status"],
            })
    print(f"Wrote {len(rows)} rows to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
