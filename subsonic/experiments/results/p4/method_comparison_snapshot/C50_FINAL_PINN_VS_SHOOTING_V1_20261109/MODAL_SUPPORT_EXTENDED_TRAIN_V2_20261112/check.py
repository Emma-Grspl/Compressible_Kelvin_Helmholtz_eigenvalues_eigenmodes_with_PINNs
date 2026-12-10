import ast
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

work = Path(sys.argv[1]).resolve(strict=True)
out = Path(sys.argv[2]).resolve(strict=True)
src = Path(sys.argv[3]).resolve(strict=True)
task = int(sys.argv[4])

assert 0 <= task < 9

repo = work / "These_PINN_KH_RT"
sys.path.insert(0, str(repo))

from classical_solver.subsonic.mstab17_subsonic_solver import (
    Mstab17SubsonicSolver
)
from scripts.compare_kh_subsonic_fixed_mach_modal_candidates import (
    normalize_full_mode
)

tree = ast.parse(src.read_text())
functions = [
    x for x in tree.body
    if isinstance(x, ast.FunctionDef)
    and x.name == "reconstruct"
]
assert len(functions) == 1

exec(
    compile(
        ast.Module(body=functions, type_ignores=[]),
        str(src),
        "exec"
    ),
    globals()
)

manifest = json.loads((out / "SELECTION.json").read_text())
selected = manifest["anchors"]

coord_path = (
    work / "KH_C50_N720_DATASETS_v1"
    / "TRAIN/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv"
)

assert hashlib.sha256(coord_path.read_bytes()).hexdigest() == (
    manifest["coordinates_sha256"]
)

def interp(x, y, z):
    return (
        np.interp(x, y, z.real)
        + 1j * np.interp(x, y, z.imag)
    )

def compare(a, b):
    x = np.linspace(-9.0, 9.0, 1801)

    y0, p0, q0 = a
    y1, p1, q1 = b

    assert y0[0] <= -9 and y0[-1] >= 9
    assert y1[0] <= -9 and y1[-1] >= 9

    p0 = interp(x, y0, p0)
    q0 = interp(x, y0, q0)
    p1 = interp(x, y1, p1)
    q1 = interp(x, y1, q1)

    phase = np.vdot(p1, p0)
    assert abs(phase) > 0
    phase /= abs(phase)

    p1 = p1 * phase
    q1 = q1 * phase

    def relative(a, b):
        return float(
            np.linalg.norm(a-b) / np.linalg.norm(a)
        )

    def overlap(a, b):
        return float(
            abs(np.vdot(a, b))
            / (np.linalg.norm(a)*np.linalg.norm(b))
        )

    return dict(
        p_rel=relative(p0, p1),
        q_rel=relative(q0, q1),
        p_overlap=overlap(p0, p1),
        q_overlap=overlap(q0, q1)
    )

results = []

for item in selected:
    if item["selection_position"] % 9 != task:
        continue

    t0 = time.perf_counter()
    idx = item["train_index"]
    mach = item["Mach"]
    alpha = item["alpha"]

    result = dict(
        train_index=idx,
        Mach=mach,
        eta=item["eta"],
        alpha=alpha,
        status="pending"
    )

    try:
        old = Mstab17SubsonicSolver(
            alpha, mach, match_y=1.0
        )

        new = Mstab17SubsonicSolver(
            alpha, mach,
            match_y=1.0,
            min_y_limit=12.0
        )

        ref = old.solve()

        result["original_solver_success"] = bool(ref.success)
        result["ci_fixed"] = float(ref.ci)

        if not ref.success:
            raise RuntimeError("Original TRAIN solver unsuccessful")

        ci = float(ref.ci)

        old_mode = reconstruct(
            old, ci, float(ref.ln_p_start_right)
        )

        amp = minimize_scalar(
            lambda z: new.stage2_objective(z, ci),
            bounds=(-15.0, 5.0),
            method="bounded"
        )

        assert amp.success
        assert math.isfinite(float(amp.fun))
        assert float(amp.fun) < 0.01

        new_mode = reconstruct(
            new, ci, float(amp.x)
        )

        metrics = compare(old_mode, new_mode)
        new_stage1 = float(new.stage1_mismatch(ci))

        stable = (
            metrics["p_rel"] < 1e-3
            and metrics["q_rel"] < 1e-3
            and metrics["p_overlap"] > 0.999
            and metrics["q_overlap"] > 0.999
            and new_stage1 < 0.05
        )

        result.update(
            status="ok",
            stable=bool(stable),
            original_limit=float(
                old.estimate_y_limit(ci)
            ),
            extended_limit=float(
                new.estimate_y_limit(ci)
            ),
            extended_stage1=new_stage1,
            extended_stage2=float(amp.fun),
            **metrics
        )

    except Exception as exc:
        result["status"] = "error"
        result["error"] = (
            type(exc).__name__ + ": " + str(exc)
        )

    result["elapsed_s"] = time.perf_counter()-t0
    results.append(result)

    print(
        "[TRAIN]",
        idx,
        "status=", result["status"],
        "stable=", result.get("stable"),
        "p_L2=", result.get("p_rel"),
        "q_L2=", result.get("q_rel"),
        "error=", result.get("error", ""),
        flush=True
    )

assert results

path = out / f"PART_{task:02d}.json"
assert not path.exists()

path.write_text(json.dumps(
    results, indent=2, allow_nan=False
) + "\n")

print("[DONE]", path, flush=True)
