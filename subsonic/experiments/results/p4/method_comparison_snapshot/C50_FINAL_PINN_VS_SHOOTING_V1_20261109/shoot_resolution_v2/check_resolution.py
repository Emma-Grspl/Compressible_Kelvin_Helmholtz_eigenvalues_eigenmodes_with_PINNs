import csv
import importlib.util
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

work = Path(sys.argv[1]).resolve(strict=True)
release = work / "C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"
campaign = "C50_N720_SPECTRAL_MODAL_FULL_01"
run = release / "runs" / campaign

os.environ["BASELINE_DIR"] = str(release)
sys.path.insert(0, str(release))
sys.path.insert(0, str(release / "scripts"))

from evaluation_core import metrics

pid = "T2000_0000"
refdir = run / "sealed_references/sealed_test2000_v1/labels"
meta = json.loads((refdir / f"{pid}.json").read_text())

with np.load(refdir / f"{pid}.npz", allow_pickle=False) as z:
    yref = z["y"].copy()

with (run / "final_evaluation/SEALED_RESULTS.csv").open(
    newline=""
) as f:
    selected = [
        r for r in csv.DictReader(f)
        if r["test_id"] == pid
    ]

assert len(selected) == 1

alpha = float(meta["alpha"])
mach = float(meta["Mach"])
ci_ref = float(meta["ci"])
ci0 = float(selected[0]["ci_pred"])
L = max(abs(float(yref[0])), abs(float(yref[-1])))

label = {
    "Mach": mach,
    "alpha": alpha,
    "ci": ci_ref,
    "npz_path": str(refdir / f"{pid}.npz"),
}

source = (
    work / "These_PINN_KH_RT/scripts"
    / "check_subsonic_classical_box_resolution_convergence.py"
)

spec = importlib.util.spec_from_file_location(
    "c50_resolution_check_v2", source
)
assert spec is not None and spec.loader is not None

shoot = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = shoot
spec.loader.exec_module(shoot)

print("========== CONFIGURATION ==========", flush=True)
print("Point:", pid, flush=True)
print("Mach:", mach, flush=True)
print("Alpha:", alpha, flush=True)
print("Reference ci:", ci_ref, flush=True)
print("Initialisation PINN ci:", ci0, flush=True)
print("Domaine [-L,L]:", L, flush=True)

for N in (1201, 2401, 4801):
    print(f"\n========== N={N} ==========", flush=True)

    t0 = time.perf_counter()

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)

            result = shoot.solve_point(
                alpha, mach, 0.0, ci0, L, N
            )

            t1 = time.perf_counter()

            y, p, q = shoot.integrate_rk4(
                alpha,
                mach,
                complex(result.cr, result.ci),
                L,
                N,
            )

            p0 = (
                np.interp(0.0, y, p.real)
                + 1j * np.interp(0.0, y, p.imag)
            )

            if not (
                np.isfinite(p0.real)
                and np.isfinite(p0.imag)
                and abs(p0) > 1e-250
            ):
                raise FloatingPointError(
                    "Normalisation modale invalide"
                )

            p = p / p0
            q = q / p0

            pp = (
                np.interp(yref, y, p.real)
                + 1j * np.interp(yref, y, p.imag)
            )

            qq = (
                np.interp(yref, y, q.real)
                + 1j * np.interp(yref, y, q.imag)
            )

            values = metrics(
                lambda yy, mm, aa: (
                    pp, qq, result.ci
                ),
                label,
                {},
            )

            t2 = time.perf_counter()

        print("Pas spatial:", 2*L/(N-1))
        print("Solver success:", result.success)
        print("cr:", result.cr)
        print("ci:", result.ci)
        print("ci_abs_err:", values["ci_abs_err"])
        print("omega_abs_err:", values["omega_abs_err"])
        print("residual_norm:", result.residual_norm)
        print("nfev:", result.nfev)
        print("p_rel:", values["p_rel"])
        print("q_rel:", values["q_rel"])
        print("p_overlap:", values["p_overlap"])
        print("q_overlap:", values["q_overlap"])
        print(
            "Six metrics within thresholds:",
            values["historical_six_threshold_pass"]
        )
        print(
            "Accepted joint (requires solver success):",
            bool(
                result.success
                and values["historical_six_threshold_pass"]
            )
        )
        print("Shooting time (s):", t1-t0)
        print("Mode time (s):", t2-t1)
        print("Total time (s):", t2-t0)
        print("Runtime warnings:", len(caught))
        print("Cr physical branch check: pending tolerance validation")

    except Exception as exc:
        print(
            "[ERROR]",
            type(exc).__name__,
            str(exc),
            flush=True,
        )

print("\n[PASS] Diagnostic de resolution termine", flush=True)
print("[INFO] Aucun actif scientifique modifie", flush=True)
