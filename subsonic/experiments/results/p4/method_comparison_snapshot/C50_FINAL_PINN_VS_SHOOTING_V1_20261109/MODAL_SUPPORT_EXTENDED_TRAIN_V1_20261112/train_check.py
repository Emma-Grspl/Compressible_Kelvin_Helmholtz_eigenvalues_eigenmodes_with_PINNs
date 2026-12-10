import ast
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

work = Path(sys.argv[1]).resolve(strict=True)
out = Path(sys.argv[2]).resolve(strict=True)
source = Path(sys.argv[3]).resolve(strict=True)

repo = work / "These_PINN_KH_RT"
sys.path.insert(0, str(repo))

from classical_solver.subsonic.mstab17_subsonic_solver import (
    Mstab17SubsonicSolver
)
from scripts.compare_kh_subsonic_fixed_mach_modal_candidates import (
    normalize_full_mode
)

# Réemploi exact de la reconstruction validée.
tree = ast.parse(source.read_text())
functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "reconstruct"
]

assert len(functions) == 1

module = ast.Module(body=functions, type_ignores=[])
exec(compile(module, str(source), "exec"), globals())

coord_path = (
    work / "KH_C50_N720_DATASETS_v1"
    / "TRAIN/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv"
)

with coord_path.open(newline="") as f:
    anchors = list(csv.DictReader(f))

assert len(anchors) == 720

def interpolate(x, y, z):
    return (
        np.interp(x, y, z.real)
        + 1j * np.interp(x, y, z.imag)
    )

def compare(original_mode, extended_mode):
    x = np.linspace(-9.0, 9.0, 1801)

    y0, p0, q0 = original_mode
    y1, p1, q1 = extended_mode

    assert x[0] >= max(y0[0], y1[0])
    assert x[-1] <= min(y0[-1], y1[-1])

    p0 = interpolate(x, y0, p0)
    q0 = interpolate(x, y0, q0)
    p1 = interpolate(x, y1, p1)
    q1 = interpolate(x, y1, q1)

    # Alignement d'une phase globale commune à p et q.
    phase = np.vdot(p1, p0)
    assert abs(phase) > 0
    phase /= abs(phase)

    p1 *= phase
    q1 *= phase

    return {
        "p_relative_L2": float(
            np.linalg.norm(p1-p0) / np.linalg.norm(p0)
        ),
        "q_relative_L2": float(
            np.linalg.norm(q1-q0) / np.linalg.norm(q0)
        ),
        "p_overlap": float(
            abs(np.vdot(p0, p1))
            / (np.linalg.norm(p0)*np.linalg.norm(p1))
        ),
        "q_overlap": float(
            abs(np.vdot(q0, q1))
            / (np.linalg.norm(q0)*np.linalg.norm(q1))
        )
    }

results = []

for index in (0, 359, 719):
    row = anchors[index]
    mach = float(row["Mach"])
    alpha = float(row["alpha"])

    original = Mstab17SubsonicSolver(
        alpha, mach, match_y=1.0
    )
    extended = Mstab17SubsonicSolver(
        alpha, mach,
        match_y=1.0,
        min_y_limit=12.0
    )

    reference = original.solve()
    assert reference.success

    ci = float(reference.ci)

    # Le même ci est utilisé pour les deux reconstructions.
    old_mode = reconstruct(
        original, ci, float(reference.ln_p_start_right)
    )

    amplitude = minimize_scalar(
        lambda z: extended.stage2_objective(z, ci),
        bounds=(-15.0, 5.0),
        method="bounded"
    )

    assert amplitude.success
    assert float(amplitude.fun) < 1e-2

    new_mode = reconstruct(
        extended, ci, float(amplitude.x)
    )

    comparison = compare(old_mode, new_mode)

    result = {
        "train_index": index,
        "Mach": mach,
        "alpha": alpha,
        "ci_fixed": ci,
        "original_y_limit": float(
            original.estimate_y_limit(ci)
        ),
        "extended_y_limit": float(
            extended.estimate_y_limit(ci)
        ),
        "extended_stage2_mismatch": float(amplitude.fun),
        **comparison
    }

    results.append(result)

    print(
        f"[TRAIN {index}] "
        f"L_original={result['original_y_limit']:.5f} "
        f"L_extended={result['extended_y_limit']:.5f} "
        f"p_L2={comparison['p_relative_L2']:.6e} "
        f"q_L2={comparison['q_relative_L2']:.6e} "
        f"p_overlap={comparison['p_overlap']:.8f} "
        f"q_overlap={comparison['q_overlap']:.8f}",
        flush=True
    )

report = {
    "schema": "C50_MODAL_SUPPORT_TRAIN_V1",
    "source_reconstruction_sha256": hashlib.sha256(
        source.read_bytes()
    ).hexdigest(),
    "train_indices": [0, 359, 719],
    "fixed_ci": True,
    "original_match_y": 1.0,
    "extended_min_y_limit": 12.0,
    "comparison_interval": [-9.0, 9.0],
    "results": results
}

with (out / "TRAIN_DIAGNOSTIC.json").open("x") as f:
    json.dump(report, f, indent=2, allow_nan=False)
    f.write("\n")

print("[DONE] Diagnostic TRAIN uniquement", flush=True)
