import csv
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

work = Path(sys.argv[1]).resolve(strict=True)
out = Path(sys.argv[2]).resolve(strict=True)

repo = work / "These_PINN_KH_RT"
source = repo / "classical_solver/subsonic/mstab17_subsonic_solver.py"

expected_sha = (
    "0a5c16b6ba400d01a3aa739194979e6d4ee107dcf3e3c7f66fdfd878724f2db8"
)

source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
assert source_sha == expected_sha, "Original classical solver changed"

sys.path.insert(0, str(repo))

from classical_solver.subsonic.mstab17_subsonic_solver import (
    Mstab17SubsonicSolver
)
from scripts.compare_kh_subsonic_fixed_mach_modal_candidates import (
    normalize_full_mode
)

coordinates = (
    work / "KH_C50_N720_DATASETS_v1/TRAIN"
    / "ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv"
)

with coordinates.open(newline="") as f:
    anchors = list(csv.DictReader(f))

assert len(anchors) == 720

selected = [(i, anchors[i]) for i in (0, 359, 719)]

SEEDS = (1234, 2345, 3456)
CI_MIN = 0.001
CI_MAX = 1.0
STEP = 0.02
MAXFEV = 80
MATCH_Y = 1.0


def local_search(solver, ci0):
    second = ci0 + STEP
    if second > CI_MAX:
        second = ci0 - STEP

    simplex = np.array([[ci0], [second]])

    def objective(x):
        ci = float(x[0])

        if not CI_MIN <= ci <= CI_MAX:
            return 1e6

        val = float(solver.stage1_mismatch(ci))
        return val if math.isfinite(val) else 1e6

    return minimize(
        objective,
        x0=[ci0],
        method="Nelder-Mead",
        bounds=[(CI_MIN, CI_MAX)],
        options={
            "initial_simplex": simplex,
            "xatol": 1e-4,
            "fatol": 1e-6,
            "maxiter": MAXFEV,
            "maxfev": MAXFEV
        }
    )


def reconstruct(solver, ci, ln_p_right):
    left, right, _ = solver.get_trajectories(
        ci, ln_p_start_right=ln_p_right
    )

    if not (left.success and right.success):
        raise RuntimeError("Riccati integration failed")

    yl, yr = left.t, right.t

    kl, ql, ll, phil = left.y
    kr, qr, lr, phir = right.y

    phase = (
        solver._interp_component(0.0, left, 3)
        - solver._interp_component(0.0, right, 3)
    )

    pl = np.exp(ll) * np.exp(1j * phil)
    pr = np.exp(lr) * np.exp(1j * (phir + phase))

    mask = yl < 0.0

    y = np.concatenate([yl[mask], yr[::-1]])
    p = np.concatenate([pl[mask], pr[::-1]])

    gamma = np.concatenate([
        (kl + 1j * ql)[mask],
        (kr + 1j * qr)[::-1]
    ])

    c = 1j * ci
    ub = np.tanh(y)
    dub = 1.0 / np.cosh(y)**2
    py = gamma * p

    v = -py / (1j * solver.alpha * (ub - c))

    u = -(
        dub * v + 1j * solver.alpha * p
    ) / (1j * solver.alpha * (ub - c))

    rho = p * solver.Mach**2

    fields = normalize_full_mode(y, u, v, p, rho)

    for key in ("y", "p", "u", "v", "rho"):
        assert np.all(np.isfinite(fields[key])), (
            f"Nonfinite modal field: {key}"
        )

    yy = np.asarray(fields["y"])
    q = (
        -1j * solver.alpha * (np.tanh(yy) - c)
        * np.asarray(fields["v"])
    )

    assert np.all(np.isfinite(q))
    assert len(yy) >= 100
    assert np.all(np.diff(yy) > 0)
    assert yy[0] <= -9.0 and yy[-1] >= 9.0

    return len(y), float(np.max(np.abs(fields["p"])))


print("SOURCE_SHA256:", source_sha, flush=True)
print("COORDINATES:", coordinates, flush=True)
print("MATCH_Y:", MATCH_Y, flush=True)
print("SEEDS:", SEEDS, flush=True)
print("OPTIMIZER: Nelder-Mead, maxfev=80", flush=True)

results = []

for index, anchor in selected:

    mach = float(anchor["Mach"])
    alpha = float(anchor["alpha"])
    eta = float(anchor["eta"])

    assert abs(
        alpha - eta * math.sqrt(1 - mach**2)
    ) < 1e-10

    original = Mstab17SubsonicSolver(alpha, mach)
    assert original.match_y == MATCH_Y

    reference = original.solve()

    print(
        "[ORIGINAL_TRAIN]",
        "train=", index,
        "ci=", reference.ci,
        "stage1=", reference.stage1_mismatch,
        "stage2=", reference.stage2_mismatch,
        "success=", reference.success,
        flush=True
    )

    left, right, _ = original.get_trajectories(0.1)

    print(
        "[MATCH_AUDIT]",
        "TRAIN_INDEX=", index,
        "original_match_y=", original.match_y,
        "left_y_max=", float(left.t.max()),
        "right_y_max=", float(right.t.max()),
        flush=True
    )

    for seed in SEEDS:

        rng = np.random.default_rng(
            np.random.SeedSequence([seed, index])
        )

        ci0 = float(rng.uniform(CI_MIN, CI_MAX))

        record = {
            "train_index": index,
            "seed": seed,
            "ci0": ci0,
            "Mach": mach,
            "eta": eta,
            "alpha": alpha,
            "match_y": MATCH_Y,
            "train_original_ci": float(reference.ci),
            "train_original_success": bool(reference.success)
        }

        t0 = time.perf_counter()

        try:
            solver = Mstab17SubsonicSolver(
                alpha, mach, match_y=MATCH_Y
            )

            optimum = local_search(solver, ci0)
            t1 = time.perf_counter()

            ci = float(optimum.x[0])
            mismatch = float(optimum.fun)

            record.update({
                "ci": ci,
                "stage1_mismatch": mismatch,
                "optimizer_success": bool(optimum.success),
                "nfev": int(optimum.nfev),
                "optimizer_message": str(optimum.message),
                "spectral_time_s": t1 - t0
            })

            stage1_ok = (
                math.isfinite(mismatch)
                and CI_MIN <= ci <= CI_MAX
                and mismatch < 1e-4
            )

            record["stage1_residual_certified"] = bool(stage1_ok)
            record["optimizer_normal_termination"] = bool(
                optimum.success
            )

            if stage1_ok:

                amplitude = minimize_scalar(
                    lambda z: solver.stage2_objective(z, ci),
                    bounds=(-15.0, 5.0),
                    method="bounded"
                )

                stage2_ok = bool(
                    amplitude.success
                    and math.isfinite(float(amplitude.fun))
                    and amplitude.fun < 1e-2
                )

                record.update({
                    "stage2_mismatch": float(amplitude.fun),
                    "stage2_success": bool(amplitude.success),
                    "amplitude_time_s":
                        time.perf_counter() - t1
                })

                if stage2_ok:

                    n_y, max_p = reconstruct(
                        solver, ci, float(amplitude.x)
                    )

                    record.update({
                        "numerical_success": True,
                        "mode_valid": True,
                        "n_y": n_y,
                        "max_abs_p": max_p
                    })

                else:
                    record.update({
                        "numerical_success": False,
                        "mode_valid": False
                    })

            else:
                record.update({
                    "numerical_success": False,
                    "mode_valid": False
                })

        except Exception as exc:

            record.update({
                "numerical_success": False,
                "mode_valid": False,
                "error": repr(exc),
                "traceback": traceback.format_exc()[-1200:]
            })

        record["total_time_s"] = time.perf_counter() - t0

        if "ci" in record:
            record["ci_abs_error_vs_train_original"] = abs(
                record["ci"] - float(reference.ci)
            )
            record["same_branch_1e_2"] = bool(
                reference.success
                and record["numerical_success"]
                and record["ci_abs_error_vs_train_original"] < 1e-2
            )
        else:
            record["same_branch_1e_2"] = False

        results.append(record)

        print(
            "[PILOT]",
            "train=", index,
            "seed=", seed,
            "ci0=", round(ci0, 6),
            "ci=", record.get("ci"),
            "stage1=", record.get("stage1_mismatch"),
            "opt_success=", record.get("optimizer_success"),
            "nfev=", record.get("nfev"),
            "residual_certified=", record.get("stage1_residual_certified"),
            "success=", record["numerical_success"],
            "same_branch=", record.get("same_branch_1e_2"),
            "mode_valid=", record["mode_valid"],
            "time_s=", round(record["total_time_s"], 3),
            flush=True
        )

assert len(results) == 9

print(
    "[SUMMARY]",
    "residual_certified=",
    sum(bool(r.get("stage1_residual_certified")) for r in results),
    "optimizer_normal_termination=",
    sum(bool(r.get("optimizer_success")) for r in results),
    "modal_success=",
    sum(bool(r.get("mode_valid")) for r in results),
    "same_branch=",
    sum(bool(r.get("same_branch_1e_2")) for r in results),
    flush=True
)

payload = {
    "schema": "C50_MSTAB17_LOCAL_NM_V3_RESIDUAL_CERTIFIED",
    "source_sha256": source_sha,
    "match_y": MATCH_Y,
    "ci_range": [CI_MIN, CI_MAX],
    "initial_simplex_step": STEP,
    "maxfev": MAXFEV,
    "points_origin": "TRAIN_720_only",
    "results": results
}

with (out / "PREFLIGHT_RESULTS.json").open("x") as f:
    json.dump(payload, f, indent=2, allow_nan=False)
    f.write("\n")

print(
    "[DONE] 9 TRAIN-only random-seeded pilots",
    flush=True
)
print("[INFO] Aucun point TEST utilise", flush=True)
