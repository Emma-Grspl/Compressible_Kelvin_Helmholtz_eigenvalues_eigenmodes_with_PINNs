#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(
    "Part_I/experiments/article_redesign/"
    "P1_single_point_physics_only"
)

SEEDS = [1234, 2345, 3456, 4567, 5678]

EPS = 1.0e-14


def cplx(df, real_col, imag_col):
    return (
        df[real_col].to_numpy(dtype=float)
        + 1j * df[imag_col].to_numpy(dtype=float)
    )


def rel_l2(pred, ref, mask=None):
    if mask is not None:
        pred = pred[mask]
        ref = ref[mask]

    denom = np.linalg.norm(ref)

    if denom < EPS:
        return np.nan

    return float(
        np.linalg.norm(pred - ref)
        / denom
    )


rows = []

for seed in SEEDS:
    audit_dir = (
        ROOT
        / "runs_10k"
        / f"seed_{seed}"
        / "eigenpair_audit_10k"
    )

    summary = pd.read_csv(
        audit_dir / "eigenpair_summary.csv"
    ).iloc[0]

    profile = pd.read_csv(
        audit_dir / "eigenpair_profile.csv"
    )

    y = profile["y"].to_numpy(dtype=float)

    core = (
        profile["core_mask"]
        .to_numpy(dtype=int)
        .astype(bool)
    )

    p_ref = cplx(
        profile,
        "p_ref_real",
        "p_ref_imag",
    )

    p_pred = cplx(
        profile,
        "p_pred_real",
        "p_pred_imag",
    )

    py_ref = cplx(
        profile,
        "p_y_ref_real",
        "p_y_ref_imag",
    )

    py_pred = cplx(
        profile,
        "p_y_pred_real",
        "p_y_pred_imag",
    )

    u_ref = cplx(
        profile,
        "u_ref_real",
        "u_ref_imag",
    )

    v_ref = cplx(
        profile,
        "v_ref_real",
        "v_ref_imag",
    )

    alpha = float(summary["alpha"])

    ci_pred = float(summary["ci_pred"])
    ci_ref = float(summary["ci_ref"])

    c_pred = 1j * ci_pred
    c_ref = 1j * ci_ref

    U = np.tanh(y)

    # Stable sech^2(y)
    Uy = 1.0 - U**2

    ia = 1j * alpha

    # -------------------------------------------------------------
    # A — actual predicted eigenpair
    #     PINN mode + PINN eigenvalue
    # -------------------------------------------------------------

    v_actual = -py_pred / (
        ia * (U - c_pred)
    )

    u_actual = -(
        Uy * v_actual
        + ia * p_pred
    ) / (
        ia * (U - c_pred)
    )

    # -------------------------------------------------------------
    # B — modal contribution
    #     PINN mode + exact classical eigenvalue
    # -------------------------------------------------------------

    v_mode_cref = -py_pred / (
        ia * (U - c_ref)
    )

    u_mode_cref = -(
        Uy * v_mode_cref
        + ia * p_pred
    ) / (
        ia * (U - c_ref)
    )

    # -------------------------------------------------------------
    # C — spectral contribution
    #     exact classical mode + PINN eigenvalue
    # -------------------------------------------------------------

    v_ref_cpred = -py_ref / (
        ia * (U - c_pred)
    )

    u_ref_cpred = -(
        Uy * v_ref_cpred
        + ia * p_ref
    ) / (
        ia * (U - c_pred)
    )

    row = {
        "seed": seed,

        "ci_pred": ci_pred,
        "ci_ref": ci_ref,
        "ci_rel_error": float(
            summary["ci_rel_error"]
        ),

        # Actual predicted eigenpair
        "v_actual_rel_full":
            rel_l2(v_actual, v_ref),

        "v_actual_rel_core":
            rel_l2(v_actual, v_ref, core),

        "u_actual_rel_full":
            rel_l2(u_actual, u_ref),

        "u_actual_rel_core":
            rel_l2(u_actual, u_ref, core),

        # PINN mode but exact eigenvalue
        "v_mode_at_cref_rel_full":
            rel_l2(v_mode_cref, v_ref),

        "v_mode_at_cref_rel_core":
            rel_l2(v_mode_cref, v_ref, core),

        "u_mode_at_cref_rel_full":
            rel_l2(u_mode_cref, u_ref),

        "u_mode_at_cref_rel_core":
            rel_l2(u_mode_cref, u_ref, core),

        # Exact mode but PINN eigenvalue
        "v_refmode_at_cpred_rel_full":
            rel_l2(v_ref_cpred, v_ref),

        "v_refmode_at_cpred_rel_core":
            rel_l2(v_ref_cpred, v_ref, core),

        "u_refmode_at_cpred_rel_full":
            rel_l2(u_ref_cpred, u_ref),

        "u_refmode_at_cpred_rel_core":
            rel_l2(u_ref_cpred, u_ref, core),
    }

    rows.append(row)


out = pd.DataFrame(rows)

output = (
    ROOT
    / "analysis"
    / "p1_primitive_error_decomposition_10k.csv"
)

out.to_csv(
    output,
    index=False,
)

pd.set_option(
    "display.max_columns",
    None,
)

print()
print("=" * 120)
print("P1 PRIMITIVE-ERROR DECOMPOSITION — 10k")
print("=" * 120)

display_cols = [
    "seed",
    "ci_rel_error",

    "v_actual_rel_full",
    "v_mode_at_cref_rel_full",
    "v_refmode_at_cpred_rel_full",

    "u_actual_rel_full",
    "u_mode_at_cref_rel_full",
    "u_refmode_at_cpred_rel_full",
]

print(
    out[display_cols]
    .to_string(index=False)
)

print()
print("Interpretation:")
print(
    "actual       = PINN mode + PINN ci"
)
print(
    "mode@c_ref   = PINN mode + exact ci"
)
print(
    "refmode@cPINN= exact mode + PINN ci"
)

print()
print("Written:", output)
