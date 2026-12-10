import csv
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

work = Path(sys.argv[1]).resolve(strict=True)

release = work / "C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"
run = release / "runs/C50_N720_SPECTRAL_MODAL_FULL_01"
refdir = run / "sealed_references/sealed_test2000_v1/labels"

pid = "T2000_0000"

meta = json.loads((refdir / f"{pid}.json").read_text())

with np.load(refdir / f"{pid}.npz", allow_pickle=False) as z:
    yref = z["y"].copy()
    assert str(z["test_id"].item()) == pid

mach = float(meta["Mach"])
alpha = float(meta["alpha"])
ci_ref = float(meta["ci"])

assert np.isfinite(yref).all()
assert np.all(np.diff(yref) > 0)

with (run / "final_evaluation/SEALED_RESULTS.csv").open(newline="") as f:
    rows = [
        r for r in csv.DictReader(f)
        if r["test_id"] == pid
    ]

assert len(rows) == 1
baseline = rows[0]
ci_pinn = float(baseline["ci_pred"])
assert math.isfinite(ci_pinn) and ci_pinn >= 0

# Charger le solveur sans modifier son code.
source = (
    work / "These_PINN_KH_RT/scripts"
    / "check_subsonic_classical_box_resolution_convergence.py"
)

spec = importlib.util.spec_from_file_location(
    "kh_c50_shooting_pilot_v1", source
)
assert spec is not None and spec.loader is not None

shoot = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = shoot
spec.loader.exec_module(shoot)

# Réutiliser le validateur scientifique figé.
sys.path.insert(0, str(release))
sys.path.insert(0, str(release / "scripts"))

from evaluation_core import metrics, predictor

label = {
    "Mach": mach,
    "alpha": alpha,
    "ci": ci_ref,
    "npz_path": str(refdir / f"{pid}.npz"),
}

L = float(max(abs(yref[0]), abs(yref[-1])))
N = 1201

print("========== POINT PILOTE ==========", flush=True)
print("ID:", pid, flush=True)
print("Mach:", mach, flush=True)
print("alpha:", alpha, flush=True)
print("ci reference:", ci_ref, flush=True)
print("ci PINN:", ci_pinn, flush=True)
print("Shooting: L =", L, "N =", N, flush=True)

print("\n========== PINN DIRECT ==========", flush=True)

try:
    chart = baseline["chart"]

    start = time.perf_counter()
    direct = predictor(run, chart, device="cpu")
    load_s = time.perf_counter() - start

    for _ in range(3):
        direct(yref, mach, alpha)

    latencies = []

    for _ in range(10):
        t0 = time.perf_counter()
        pp, qq, cc = direct(yref, mach, alpha)
        latencies.append(
            (time.perf_counter() - t0) * 1000
        )

    result = metrics(
        lambda y, m, a: (pp, qq, cc),
        label,
        {},
    )

    print("Chart:", chart, flush=True)
    print("Load time excluded (s):", load_s, flush=True)
    print("Full inference p50 (ms):",
          statistics.median(latencies), flush=True)
    print("ci matches frozen CSV:",
          abs(cc - ci_pinn) < 1e-10, flush=True)

    for key in (
        "ci_abs_err", "omega_abs_err",
        "p_rel", "q_rel",
        "p_overlap", "q_overlap",
        "historical_six_threshold_pass",
    ):
        print(key, "=", result[key], flush=True)

except Exception as exc:
    print(
        "[PINN LOADER ERROR]",
        type(exc).__name__, str(exc),
        flush=True,
    )
    print(
        "Shooting pilot continues using frozen ci_pred.",
        flush=True,
    )

def reconstruct_mode(cr, ci):
    y, p, q = shoot.integrate_rk4(
        alpha, mach, complex(cr, ci), L, N
    )

    # Même facteur de normalisation pour p et q.
    p0 = (
        np.interp(0, y, p.real)
        + 1j * np.interp(0, y, p.imag)
    )

    if not np.isfinite(p0) or abs(p0) < 1e-250:
        raise FloatingPointError("Invalid pressure normalization")

    p = p / p0
    q = q / p0

    # Interpolation sur la grille de référence.
    pp = (
        np.interp(yref, y, p.real)
        + 1j * np.interp(yref, y, p.imag)
    )

    qq = (
        np.interp(yref, y, q.real)
        + 1j * np.interp(yref, y, q.imag)
    )

    return pp, qq

def benchmark_shooting(name, cr0, ci0):
    print("\n==========", name, "==========", flush=True)
    print("Initial guess:", cr0, ci0, flush=True)

    t0 = time.perf_counter()

    try:
        solution = shoot.solve_point(
            alpha, mach,
            cr0, ci0,
            L, N,
        )

        t1 = time.perf_counter()

        print("Solver success:", solution.success, flush=True)
        print("cr:", solution.cr, flush=True)
        print("ci:", solution.ci, flush=True)
        print("Residual:", solution.residual_norm, flush=True)
        print("Function evaluations:", solution.nfev, flush=True)

        pp, qq = reconstruct_mode(
            solution.cr, solution.ci
        )

        t2 = time.perf_counter()

        result = metrics(
            lambda y, m, a: (pp, qq, solution.ci),
            label,
            {},
        )

        correct_branch = (
            solution.success
            and abs(solution.cr) < 1e-3
            and result["ci_abs_err"] <= 0.01
        )

        print("Correct branch diagnostic:",
              correct_branch, flush=True)

        for key in (
            "ci_abs_err", "ci_rel_err_reg",
            "omega_abs_err",
            "p_rel", "q_rel",
            "p_overlap", "q_overlap",
            "historical_six_threshold_pass",
        ):
            print(key, "=", result[key], flush=True)

        print("Shooting time (s):", t1 - t0, flush=True)
        print("Mode reconstruction (s):", t2 - t1, flush=True)
        print("Total shooting + modes (s):",
              t2 - t0, flush=True)

    except Exception as exc:
        print(
            "[SHOOTING ERROR]",
            type(exc).__name__, str(exc),
            flush=True,
        )
        print(
            "Elapsed until failure (s):",
            time.perf_counter() - t0,
            flush=True,
        )

benchmark_shooting(
    "PINN-SEEDED SHOOTING N720 SEED1234",
    0.0,
    ci_pinn,
)

for seed in (1234, 2345, 3456):
    rng = np.random.default_rng(seed)

    # Indépendant des prédictions et des références.
    # cr=0 fixé par la symétrie de la branche subsonique.
    ci0 = float(rng.uniform(0.01, 1.0))

    benchmark_shooting(
        f"RANDOM-SEEDED SHOOTING SEED{seed}",
        0.0,
        ci0,
    )

print("\n[PILOT COMPLETED]", flush=True)
print("All frozen scientific assets unchanged.", flush=True)
