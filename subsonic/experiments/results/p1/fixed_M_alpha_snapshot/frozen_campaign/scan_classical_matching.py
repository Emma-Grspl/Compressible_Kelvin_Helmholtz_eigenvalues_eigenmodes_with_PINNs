#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PART_I = HERE.parents[2]
CODE_ROOT = PART_I / "code"

if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from audit_p1_single_point import riccati_matching_residual


MACH = 0.5
ALPHA = 0.5
MAPPING_SCALE = 3.0
XI_BOUNDARY = 0.995
N_STEPS = 4096

CI_REFERENCE = 0.2673259130218

PINN_VALUES = {
    "seed_1234": 0.1119699329138,
    "seed_2345": 0.2656901180744,
    "seed_3456": 0.1070316582918,
}


def compute_F(ci: float) -> complex:
    return riccati_matching_residual(
        alpha=ALPHA,
        mach=MACH,
        ci=float(ci),
        mapping_scale=MAPPING_SCALE,
        xi_boundary=XI_BOUNDARY,
        n_steps=N_STEPS,
    )


def main() -> None:
    out_dir = HERE / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Broad scan of the physically relevant positive-ci range.
    ci_grid = np.linspace(0.005, 0.40, 500)

    rows = []

    print("Scanning classical matching residual...")
    for index, ci in enumerate(ci_grid):
        F = compute_F(float(ci))

        rows.append(
            {
                "ci": float(ci),
                "F_real": float(F.real),
                "F_imag": float(F.imag),
                "F_abs": float(abs(F)),
                "F_abs2": float(abs(F) ** 2),
            }
        )

        if index % 50 == 0:
            print(f"{index:4d}/{len(ci_grid)}  ci={ci:.6f}  |F|={abs(F):.6e}")

    df = pd.DataFrame(rows)

    csv_path = out_dir / "p1_classical_matching_scan.csv"
    df.to_csv(csv_path, index=False)

    print()
    print("=" * 80)
    print("GLOBAL SCAN")
    print("=" * 80)

    best = df.nsmallest(10, "F_abs")
    print(best.to_string(index=False))

    print()
    print("=" * 80)
    print("SIGN CHANGES OF Re(F)")
    print("=" * 80)

    signs = np.sign(df["F_real"].to_numpy())
    sign_change_indices = np.where(signs[:-1] * signs[1:] <= 0)[0]

    if len(sign_change_indices) == 0:
        print("No sign change detected.")
    else:
        for idx in sign_change_indices:
            left = df.iloc[idx]
            right = df.iloc[idx + 1]

            print(
                f"[{left.ci:.9f}, {right.ci:.9f}] : "
                f"F={left.F_real:+.6e} -> {right.F_real:+.6e}"
            )

    print()
    print("=" * 80)
    print("REFERENCE AND PINN VALUES")
    print("=" * 80)

    values = {
        "classical_reference": CI_REFERENCE,
        **PINN_VALUES,
    }

    point_rows = []

    for name, ci in values.items():
        F = compute_F(ci)

        point_rows.append(
            {
                "name": name,
                "ci": ci,
                "F_real": F.real,
                "F_imag": F.imag,
                "F_abs": abs(F),
            }
        )

        print(
            f"{name:20s} "
            f"ci={ci:.12f}  "
            f"F={F.real:+.9e}{F.imag:+.9e}i  "
            f"|F|={abs(F):.9e}"
        )

    pd.DataFrame(point_rows).to_csv(
        out_dir / "p1_matching_special_points.csv",
        index=False,
    )

    # Local minimum candidates on the discrete broad scan.
    values_abs = df["F_abs"].to_numpy()

    minima = []
    for i in range(1, len(df) - 1):
        if values_abs[i] < values_abs[i - 1] and values_abs[i] < values_abs[i + 1]:
            minima.append(df.iloc[i])

    print()
    print("=" * 80)
    print("DISCRETE LOCAL MINIMA OF |F|")
    print("=" * 80)

    if not minima:
        print("No discrete local minimum detected.")
    else:
        minima_df = pd.DataFrame(minima).sort_values("F_abs")
        print(minima_df.to_string(index=False))

        minima_df.to_csv(
            out_dir / "p1_matching_local_minima.csv",
            index=False,
        )

    print()
    print(f"Written: {csv_path}")


if __name__ == "__main__":
    main()
