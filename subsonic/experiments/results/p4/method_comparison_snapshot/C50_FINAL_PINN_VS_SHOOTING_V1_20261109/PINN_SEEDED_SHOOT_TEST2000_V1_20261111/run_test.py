from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

WORK = Path(sys.argv[1]).resolve(strict=True)
OUT = Path(sys.argv[2]).resolve(strict=True)
TASK = int(sys.argv[3])

assert 0 <= TASK < 180

CONFIGS = [
    (n, seed)
    for n in (680, 720, 800)
    for seed in (1234, 2345, 3456)
]
BUDGET, SEED = CONFIGS[TASK // 20]
CHUNK = TASK % 20
START = 100 * CHUNK
END = START + 100

CI_MIN = 0.001
CI_MAX = 1.0
STEP = 0.02
MAXFEV = 80
MATCH_Y = 1.0

repo = WORK / "These_PINN_KH_RT"
source = repo / "classical_solver/subsonic/mstab17_subsonic_solver.py"

expected_source_sha = (
    "0a5c16b6ba400d01a3aa739194979e6d4ee107dcf3e3c7f66fdfd878724f2db8"
)

assert hashlib.sha256(source.read_bytes()).hexdigest() == expected_source_sha

coords = (
    WORK / "KH_C50_N720_DATASETS_v1"
    / "TEST/TEST_2000_SEALED_COORDINATES.csv"
)

expected_coords_sha = (
    "2d9d334d9a166ba4bc4ca1d1320e054ee5d2123bf1350a8525969bddb347c2f5"
)

assert hashlib.sha256(coords.read_bytes()).hexdigest() == expected_coords_sha

pilot = (
    WORK / "C50_FINAL_PINN_VS_SHOOTING_V1_20261109"
    / "RANDOM_SHOOT_MSTAB17_PREFLIGHT_V3_20261111"
    / "PREFLIGHT_RESULTS.json"
)

p = json.loads(pilot.read_text())

assert p["schema"] == "C50_MSTAB17_LOCAL_NM_V3_RESIDUAL_CERTIFIED"
assert p["source_sha256"] == expected_source_sha
assert p["match_y"] == MATCH_Y
assert p["maxfev"] == MAXFEV
assert len(p["results"]) == 9
assert all(
    r.get("numerical_success")
    and r.get("mode_valid")
    and r.get("same_branch_1e_2")
    for r in p["results"]
)

sys.path.insert(0, str(repo))

from classical_solver.subsonic.mstab17_subsonic_solver import (
    Mstab17SubsonicSolver
)
from scripts.compare_kh_subsonic_fixed_mach_modal_candidates import (
    normalize_full_mode
)

release = WORK / "C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"

os.environ["BASELINE_DIR"] = str(release)
sys.path.insert(0, str(release / "scripts"))
sys.path.insert(0, str(release))

from evaluation_core import metrics
from source.runtime.metrics import modal_mask

refdir = (
    release / "runs/C50_N720_SPECTRAL_MODAL_FULL_01"
    / "sealed_references/sealed_test2000_v1/labels"
)

with coords.open(newline="") as f:
    points = list(csv.DictReader(f))

assert len(points) == 2000
assert [
    r["test_id"] for r in points
] == [
    f"T2000_{i:04d}" for i in range(2000)
]

# Initialisations issues des prédictions PINN déjà certifiées.
timing_file = (
    WORK / "C50_FINAL_PINN_VS_SHOOTING_V1_20261109"
    / "PINN_DIRECT_TIMING_V1_20261110"
    / f"full_N{BUDGET}_s{SEED}.csv"
)

timing_sha = hashlib.sha256(
    timing_file.read_bytes()
).hexdigest()

with timing_file.open(newline="") as f:
    timing_rows = list(csv.DictReader(f))

assert len(timing_rows) == 6000

by_id = {}
for record in timing_rows:
    by_id.setdefault(record["test_id"], []).append(record)

assert len(by_id) == 2000

ci0_by_point = {}
pinn_latency_by_point = {}

for point in points:
    pid = point["test_id"]
    group = by_id[pid]

    assert len(group) == 3
    assert {int(r["repeat"]) for r in group} == {0, 1, 2}

    for r in group:
        assert int(r["budget"]) == BUDGET
        assert int(r["seed"]) == SEED

        for key in ("Mach", "eta", "alpha"):
            assert abs(
                float(r[key]) - float(point[key])
            ) < 1e-12

    frozen = [float(r["ci_frozen"]) for r in group]
    inferred = [float(r["ci_pinn"]) for r in group]

    assert all(math.isfinite(x) for x in frozen)
    assert max(frozen) - min(frozen) < 1e-10
    assert all(
        abs(x - frozen[0]) < 1e-10
        for x in inferred
    )

    ci0_by_point[pid] = frozen[0]
    pinn_latency_by_point[pid] = float(np.median([
        float(r["spectral_ms"]) for r in group
    ]))

print(
    "[PINN_SOURCE]",
    f"N{BUDGET} seed{SEED}",
    "2000 predictions verified",
    "SHA256", timing_sha,
    flush=True
)

def local_search(solver, ci0):
    second = ci0 + STEP

    if second > CI_MAX:
        second = ci0 - STEP

    simplex = np.array([[ci0], [second]])

    def objective(x):
        ci = float(x[0])

        if not CI_MIN <= ci <= CI_MAX:
            return 1e6

        value = float(solver.stage1_mismatch(ci))
        return value if math.isfinite(value) else 1e6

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
    pressure = np.concatenate([pl[mask], pr[::-1]])

    gamma = np.concatenate([
        (kl + 1j * ql)[mask],
        (kr + 1j * qr)[::-1]
    ])

    c = 1j * ci
    ub = np.tanh(y)
    dub = 1.0 / np.cosh(y)**2
    py = gamma * pressure

    v = -py / (1j * solver.alpha * (ub - c))
    u = -(
        dub * v + 1j * solver.alpha * pressure
    ) / (1j * solver.alpha * (ub - c))

    rho = pressure * solver.Mach**2

    fields = normalize_full_mode(
        y, u, v, pressure, rho
    )

    for key in ("y", "p", "u", "v", "rho"):
        assert np.all(np.isfinite(fields[key])), key

    yy = np.asarray(fields["y"])
    assert len(yy) >= 100
    assert np.all(np.diff(yy) > 0)
    assert yy[0] <= -9.0 and yy[-1] >= 9.0

    pp = np.asarray(fields["p"], dtype=np.complex128)

    qq = (
        -1j * solver.alpha * (np.tanh(yy) - c)
        * np.asarray(fields["v"], dtype=np.complex128)
    )

    assert np.all(np.isfinite(qq))
    return yy, pp, qq

def interpolate_complex(x, y, f):
    return (
        np.interp(x, y, f.real)
        + 1j * np.interp(x, y, f.imag)
    )

columns = [
    "test_id", "test_index", "seed", "ci0",
    "Mach", "eta", "alpha",
    "ci_pred", "ci_ref", "ci_abs_err",
    "ci_rel_err_reg", "omega_abs_err",
    "stage1_mismatch", "stage2_mismatch",
    "optimizer_success", "optimizer_message",
    "nfev", "boundary_hit",
    "stage1_certified", "amplitude_success",
    "numerical_success", "mode_valid",
    "metric_success", "joint_success",
    "historical_six_threshold_pass",
    "p_rel", "q_rel", "p_overlap", "q_overlap",
    "rho_rel", "u_rel", "v_rel", "gamma_rel",
    "n_modal_mask", "modal_mask_size",
    "modal_mask_covered",
    "spectral_s", "amplitude_s",
    "reconstruction_s", "solve_total_s",
    "projection_s", "full_grid_s", "metrics_s",
    "n_y_native", "n_y_test",
    "error_type", "error_message",
    "source_sha256",
    "budget", "pinn_seed",
    "pinn_spectral_ms", "pinn_timing_sha256"
]

name = f"hybrid_N{BUDGET}_seed{SEED}_chunk{CHUNK:02d}"
final = OUT / f"{name}.csv"
partial = OUT / f"{name}.csv.partial"

if final.exists() or partial.exists():
    raise RuntimeError(f"Refusing overwrite: {name}")

print(
    f"[START] seed={SEED} chunk={CHUNK} "
    f"TEST={START}:{END} host={os.uname().nodename}",
    flush=True
)

with partial.open("x", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=columns, extrasaction="ignore"
    )
    writer.writeheader()

    for idx in range(START, END):
        point = points[idx]
        pid = point["test_id"]

        mach = float(point["Mach"])
        eta = float(point["eta"])
        alpha = float(point["alpha"])

        assert 0 < mach < 1 and 0 < eta < 1
        assert abs(
            alpha - eta * math.sqrt(1-mach**2)
        ) < 1e-10

        ci0 = ci0_by_point[pid]

        row = dict(
            test_id=pid, test_index=idx,
            seed=SEED, ci0=ci0,
            budget=BUDGET, pinn_seed=SEED,
            pinn_spectral_ms=pinn_latency_by_point[pid],
            pinn_timing_sha256=timing_sha,
            Mach=mach, eta=eta, alpha=alpha,
            optimizer_success=False,
            stage1_certified=False,
            amplitude_success=False,
            numerical_success=False,
            mode_valid=False,
            metric_success=False,
            joint_success=False,
            historical_six_threshold_pass=False,
            boundary_hit=False,
            spectral_s=0.0,
            amplitude_s=0.0,
            reconstruction_s=0.0,
            solve_total_s=0.0,
            projection_s="",
            full_grid_s="",
            metrics_s=0.0,
            source_sha256=expected_source_sha
        )

        native = None
        t0 = time.perf_counter()

        try:
            if not (
                math.isfinite(ci0)
                and CI_MIN <= ci0 <= CI_MAX
            ):
                raise ValueError(
                    "PINN initialisation outside solver domain"
                )

            solver = Mstab17SubsonicSolver(
                alpha, mach, match_y=MATCH_Y
            )

            optimum = local_search(solver, ci0)
            t1 = time.perf_counter()

            ci = float(optimum.x[0])
            mismatch = float(optimum.fun)

            stage1_ok = bool(
                math.isfinite(mismatch)
                and CI_MIN <= ci <= CI_MAX
                and mismatch < 1e-4
            )

            row.update(
                ci_pred=ci,
                stage1_mismatch=mismatch,
                optimizer_success=bool(optimum.success),
                optimizer_message=str(optimum.message),
                nfev=int(optimum.nfev),
                stage1_certified=stage1_ok,
                boundary_hit=bool(
                    abs(ci-CI_MIN) < 1e-10
                    or abs(ci-CI_MAX) < 1e-10
                ),
                spectral_s=t1-t0
            )

            if stage1_ok:
                amp = minimize_scalar(
                    lambda z: solver.stage2_objective(z, ci),
                    bounds=(-15.0, 5.0),
                    method="bounded"
                )

                t2 = time.perf_counter()

                stage2_ok = bool(
                    amp.success
                    and math.isfinite(float(amp.fun))
                    and float(amp.fun) < 1e-2
                )

                row.update(
                    stage2_mismatch=float(amp.fun),
                    amplitude_success=bool(amp.success),
                    amplitude_s=t2-t1
                )

                if stage2_ok:
                    native = reconstruct(
                        solver, ci, float(amp.x)
                    )

                    t3 = time.perf_counter()

                    row.update(
                        numerical_success=True,
                        mode_valid=True,
                        n_y_native=len(native[0]),
                        reconstruction_s=t3-t2
                    )

        except Exception as exc:
            row["error_type"] = type(exc).__name__
            row["error_message"] = str(exc)[:350]

        row["solve_total_s"] = time.perf_counter()-t0

        # Les références TEST sont ouvertes seulement
        # APRÈS le calcul du shooting.
        t_metric = time.perf_counter()

        try:
            meta_path = refdir / f"{pid}.json"
            mode_path = refdir / f"{pid}.npz"

            meta = json.loads(meta_path.read_text())

            assert abs(float(meta["Mach"])-mach) < 1e-12
            assert abs(float(meta["alpha"])-alpha) < 1e-12

            ci_ref = float(meta["ci"])
            row["ci_ref"] = ci_ref

            if "ci_pred" in row and math.isfinite(row["ci_pred"]):
                error = abs(row["ci_pred"]-ci_ref)
                row["ci_abs_err"] = error
                row["ci_rel_err_reg"] = (
                    error / max(abs(ci_ref), 0.05)
                )
                row["omega_abs_err"] = alpha * error

            if row["numerical_success"]:
                with np.load(
                    mode_path, allow_pickle=False
                ) as z:
                    yref = z["y"].copy()
                    pref = z["p"].copy()

                row["n_y_test"] = len(yref)

                yy, pp, qq = native

                mask = modal_mask(
                    yref, pref,
                    y_max=12.0,
                    amplitude_floor=0.02
                )

                row["modal_mask_size"] = int(mask.sum())

                coverage = (
                    (yref >= yy[0]-1e-9)
                    & (yref <= yy[-1]+1e-9)
                )

                row["modal_mask_covered"] = bool(
                    mask.sum() >= 2
                    and np.all(coverage[mask])
                )

                if not row["modal_mask_covered"]:
                    raise ValueError(
                        "Predicted trajectory does not "
                        "cover the reference modal mask"
                    )

                t_proj = time.perf_counter()

                x = np.clip(yref, yy[0], yy[-1])
                pgrid = interpolate_complex(x, yy, pp)
                qgrid = interpolate_complex(x, yy, qq)

                # En dehors du support modal pertinent :
                # queues nulles, pas d'extrapolation constante.
                pgrid[~coverage] = 0.0j
                qgrid[~coverage] = 0.0j

                row["projection_s"] = (
                    time.perf_counter()-t_proj
                )
                row["full_grid_s"] = (
                    row["solve_total_s"]
                    + row["projection_s"]
                )

                label = {
                    "Mach": mach,
                    "alpha": alpha,
                    "ci": ci_ref,
                    "npz_path": str(mode_path)
                }

                result = metrics(
                    lambda _y, _m, _a: (
                        pgrid, qgrid,
                        float(row["ci_pred"])
                    ),
                    label,
                    {}
                )

                for key in (
                    "p_rel", "q_rel",
                    "p_overlap", "q_overlap",
                    "rho_rel", "u_rel", "v_rel",
                    "gamma_rel", "n_modal_mask",
                    "historical_six_threshold_pass"
                ):
                    row[key] = result.get(key)

                row["metric_success"] = True
                row["joint_success"] = bool(
                    row["numerical_success"]
                    and row["historical_six_threshold_pass"]
                )

        except Exception as exc:
            row["metric_success"] = False
            row["joint_success"] = False
            row["error_type"] = (
                row.get("error_type")
                or type(exc).__name__
            )
            row["error_message"] = (
                row.get("error_message")
                or str(exc)[:350]
            )

        row["metrics_s"] = (
            time.perf_counter()-t_metric
        )

        writer.writerow(row)

        if (idx-START+1) % 10 == 0:
            f.flush()
            print(
                f"[PROGRESS] seed={SEED} "
                f"chunk={CHUNK} "
                f"{idx-START+1}/100",
                flush=True
            )

partial.rename(final)

print(
    f"[DONE] seed={SEED} "
    f"chunk={CHUNK} output={final}",
    flush=True
)
