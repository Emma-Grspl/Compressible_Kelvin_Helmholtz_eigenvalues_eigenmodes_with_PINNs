import ast
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

work = Path(sys.argv[1]).resolve(strict=True)
out = Path(sys.argv[2]).resolve(strict=True)
source = Path(sys.argv[3]).resolve(strict=True)
task = int(sys.argv[4])

assert 0 <= task < 12

base = work / "C50_FINAL_PINN_VS_SHOOTING_V1_20261109"

configs = [
    ("hybrid", n, seed)
    for n in (680, 720, 800)
    for seed in (1234, 2345, 3456)
] + [
    ("random", 0, seed)
    for seed in (1234, 2345, 3456)
]

kind, budget, seed = configs[task]

assert hashlib.sha256(source.read_bytes()).hexdigest() == (
    json.loads((out / "MANIFEST.json").read_text())[
        "reconstruction_source_sha256"
    ]
)

repo = work / "These_PINN_KH_RT"
release = work / "C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"

os.environ["WORK"] = str(work)
os.environ["BASELINE_DIR"] = str(release)

sys.path.insert(0, str(repo))

from classical_solver.subsonic.mstab17_subsonic_solver import (
    Mstab17SubsonicSolver
)
from scripts.compare_kh_subsonic_fixed_mach_modal_candidates import (
    normalize_full_mode
)

# Extraction des fonctions scientifiques originales.
# Aucun changement de leur implémentation.
tree = ast.parse(source.read_text())

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in ("reconstruct", "interpolate_complex")
]

assert len(functions) == 2

module = ast.Module(body=functions, type_ignores=[])
exec(compile(module, str(source), "exec"), globals())

sys.path.insert(0, str(release))
sys.path.insert(0, str(release / "scripts"))

from evaluation_core import metrics
from source.runtime.metrics import modal_mask

refdir = (
    release
    / "runs/C50_N720_SPECTRAL_MODAL_FULL_01"
    / "sealed_references/sealed_test2000_v1/labels"
)

if kind == "hybrid":
    srcdir = base / "PINN_SEEDED_SHOOT_TEST2000_V1_20261111"
    prefix = f"hybrid_N{budget}_seed{seed}"
else:
    srcdir = base / "RANDOM_SHOOT_TEST2000_V1_20261111"
    prefix = f"random_seed{seed}"

rows = []

for chunk in range(20):
    path = srcdir / f"{prefix}_chunk{chunk:02d}.csv"

    with path.open(newline="") as f:
        part = list(csv.DictReader(f))

    assert len(part) == 100

    for j, row in enumerate(part):
        index = chunk * 100 + j
        assert row["test_id"] == f"T2000_{index:04d}"
        assert int(row["test_index"]) == index
        assert int(row["seed"]) == seed

        if kind == "hybrid":
            assert int(row["budget"]) == budget

    rows.extend(part)

assert len(rows) == 2000

selected = [
    row for row in rows
    if "does not cover the reference modal mask"
    in (row.get("error_message") or "")
]

expected = json.loads(
    (out / "MANIFEST.json").read_text()
)["expected_counts"][prefix]

assert len(selected) == expected

fields = [
    "method", "budget", "seed", "test_id",
    "ci_fixed", "ci_ref",
    "original_stage1_mismatch",
    "extended_stage1_mismatch",
    "extended_stage2_mismatch",
    "extended_y_limit",
    "stage1_extended_legacy_pass",
    "stage2_extended_pass",
    "modal_mask_covered",
    "metric_success",
    "historical_six_threshold_pass",
    "v2_joint_success",
    "p_rel", "q_rel",
    "p_overlap", "q_overlap",
    "rho_rel", "u_rel", "v_rel", "gamma_rel",
    "ci_abs_err", "ci_rel_err_reg", "omega_abs_err",
    "reconstruction_time_s",
    "metric_time_s",
    "error_type", "error_message"
]

name = f"rescored_{prefix}.csv"
final = out / name
partial = out / (name + ".partial")

if final.exists() or partial.exists():
    raise RuntimeError("Output already exists")

print(
    "[START]", prefix,
    "cases=", len(selected),
    flush=True
)

with partial.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for original in selected:
        pid = original["test_id"]
        ci = float(original["ci_pred"])
        mach = float(original["Mach"])
        alpha = float(original["alpha"])

        assert original["numerical_success"] == "True"
        assert original["joint_success"] == "False"
        assert original["stage1_certified"] == "True"

        row = {
            "method": kind,
            "budget": budget,
            "seed": seed,
            "test_id": pid,
            "ci_fixed": ci,
            "ci_ref": original["ci_ref"],
            "original_stage1_mismatch":
                original["stage1_mismatch"],
            "stage1_extended_legacy_pass": False,
            "stage2_extended_pass": False,
            "modal_mask_covered": False,
            "metric_success": False,
            "historical_six_threshold_pass": False,
            "v2_joint_success": False,
        }

        t0 = time.perf_counter()

        try:
            solver = Mstab17SubsonicSolver(
                alpha, mach,
                match_y=1.0,
                min_y_limit=12.0
            )

            assert solver.match_y == 1.0
            assert solver.min_y_limit == 12.0

            row["extended_y_limit"] = float(
                solver.estimate_y_limit(ci)
            )

            ext_stage1 = float(
                solver.stage1_mismatch(ci)
            )

            stage1_ok = bool(
                math.isfinite(ext_stage1)
                and ext_stage1 < 0.05
            )

            row["extended_stage1_mismatch"] = ext_stage1
            row["stage1_extended_legacy_pass"] = stage1_ok

            amp = minimize_scalar(
                lambda z: solver.stage2_objective(z, ci),
                bounds=(-15.0, 5.0),
                method="bounded"
            )

            ext_stage2 = float(amp.fun)

            stage2_ok = bool(
                amp.success
                and math.isfinite(ext_stage2)
                and ext_stage2 < 0.01
            )

            row["extended_stage2_mismatch"] = ext_stage2
            row["stage2_extended_pass"] = stage2_ok

            if not (stage1_ok and stage2_ok):
                raise ValueError(
                    "Extended-domain numerical criteria failed"
                )

            yy, pp, qq = reconstruct(
                solver, ci, float(amp.x)
            )

            assert np.isfinite(pp).all()
            assert np.isfinite(qq).all()

            row["reconstruction_time_s"] = (
                time.perf_counter() - t0
            )

            # Les labels TEST sont consultés après reconstruction.
            refmeta = json.loads(
                (refdir / f"{pid}.json").read_text()
            )

            assert abs(
                float(refmeta["Mach"]) - mach
            ) < 1e-12
            assert abs(
                float(refmeta["alpha"]) - alpha
            ) < 1e-12

            refpath = refdir / f"{pid}.npz"

            with np.load(
                refpath, allow_pickle=False
            ) as z:
                yref = z["y"].copy()
                pref = z["p"].copy()

            mask = modal_mask(
                yref, pref,
                y_max=12.0,
                amplitude_floor=0.02
            )

            coverage = (
                (yref >= yy[0] - 1e-9)
                & (yref <= yy[-1] + 1e-9)
            )

            covered = bool(
                mask.sum() >= 2
                and np.all(coverage[mask])
            )

            row["modal_mask_covered"] = covered

            if not covered:
                raise ValueError(
                    "Extended domain still does not cover mask"
                )

            x = np.clip(yref, yy[0], yy[-1])

            pgrid = interpolate_complex(x, yy, pp)
            qgrid = interpolate_complex(x, yy, qq)

            pgrid[~coverage] = 0.0j
            qgrid[~coverage] = 0.0j

            label = {
                "Mach": mach,
                "alpha": alpha,
                "ci": float(refmeta["ci"]),
                "npz_path": str(refpath)
            }

            tm = time.perf_counter()

            with np.errstate(
                invalid="ignore",
                divide="ignore"
            ):
                result = metrics(
                    lambda _y, _m, _a: (
                        pgrid, qgrid, ci
                    ),
                    label,
                    {}
                )

            row["metric_time_s"] = (
                time.perf_counter() - tm
            )

            row["metric_success"] = True

            for key in (
                "p_rel", "q_rel",
                "p_overlap", "q_overlap",
                "rho_rel", "u_rel", "v_rel", "gamma_rel",
                "ci_abs_err", "ci_rel_err_reg",
                "omega_abs_err"
            ):
                value = result.get(key)
                if value is not None:
                    try:
                        value = float(value)
                        if math.isfinite(value):
                            row[key] = value
                    except (TypeError, ValueError):
                        pass

            passed = bool(
                result.get(
                    "historical_six_threshold_pass",
                    False
                )
            )

            row["historical_six_threshold_pass"] = passed
            row["v2_joint_success"] = passed

        except Exception as exc:
            row["error_type"] = type(exc).__name__
            row["error_message"] = str(exc)[:350]

        writer.writerow(row)

    f.flush()

partial.rename(final)

print(
    "[DONE]", prefix,
    "cases=", len(selected),
    flush=True
)
