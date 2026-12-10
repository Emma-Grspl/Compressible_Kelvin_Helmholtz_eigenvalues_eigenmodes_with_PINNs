#!/usr/bin/env python3
"""P1 V4: Diagnose nominal integration/optimizer failures on 2 sonic-edge points.

Frozen P1 source and V1/V3 results are READ ONLY. Writes exclusively into
--output-dir/results/task_XXX. This is a diagnostic, NOT a REF2000 certificate.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

TASKS = (1, 2)
EXPECTED = {1: (1.6, 0.255), 2: (1.75, 0.235)}


def load_rows(p: Path):
    with p.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def only(rows, key, value):
    found = [r for r in rows if r.get(key) == value]
    if len(found) != 1:
        raise RuntimeError(f"Expected one {key}={value}, found {len(found)}")
    return found[0]


def emit_json(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True, default=str) + "\n"


def finite_float(x):
    val = float(x)
    return val if math.isfinite(val) else None


def setup(p1: Path, v3: Path):
    code = p1 / "code"
    if not code.is_dir():
        raise RuntimeError(f"No frozen code: {code}")
    manifest = json.loads((p1 / "SOURCE_SHA256.json").read_text())
    for row in manifest:
        file = p1 / row["frozen"]
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
            raise RuntimeError(f"Frozen SHA256 mismatch: {file}")
    points = load_rows(p1 / "audit/audit_points.csv")
    if len(points) != 4:
        raise RuntimeError("Expected exactly 4 P1 calibration points")
    config = json.loads((p1 / "audit/audit_config.json").read_text())
    prod = json.loads((code / "configs/production/classical/dense_supersonic_campaign_config.json").read_text())
    nominal = only(config["spectral_settings"], "id", "accuracy_nominal")
    prior = {}
    for i in TASKS:
        row = points[i]
        M, a = float(row["Mach"]), float(row["alpha"])
        if abs(M - EXPECTED[i][0]) > 1e-10 or abs(a - EXPECTED[i][1]) > 1e-10:
            raise RuntimeError(f"P1 task {i} coordinate mismatch: {M},{a}")
        v1 = only(load_rows(p1 / f"audit/tasks/task_{i:03d}/spectral_runs.csv"), "audit_setting", "box_L50")
        if str(v1["accepted"]).strip().lower() != "true":
            raise RuntimeError(f"task {i}: no accepted strict V1 seed")
        v3_rows = load_rows(v3 / f"results/task_{i:03d}/spectral_runs.csv")
        v3_l50 = only(v3_rows, "audit_setting", "box_L50")
        v3_nominal = only(v3_rows, "audit_setting", "accuracy_nominal")
        prior[i] = dict(point=(M, a), v1=v1, v3_l50=v3_l50, v3_nominal=v3_nominal)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(code.resolve()))
    import scripts
    from scripts.evaluation import run_dense_supersonic_campaign as campaign
    for mod in (scripts, campaign):
        p = Path(mod.__file__).resolve()
        if not p.is_relative_to(code.resolve()):
            raise RuntimeError(f"Python imported outside P1/code: {p}")
    return prior, prod, nominal, campaign


def analyze(p1: Path, v3: Path, out: Path, i: int):
    import numpy as np
    prior, prod, nominal, campaign = setup(p1, v3)
    task_out = out / "results" / f"task_{i:03d}"
    result_path = task_out / "NOMINAL_DIAG_V4.json"
    if result_path.exists():
        print("[EXISTS] Diagnostic immutable:", result_path)
        return 0
    if task_out.exists() and any(task_out.iterdir()):
        raise RuntimeError(f"V4 task output already populated; do not overwrite: {task_out}")
    entry = prior[i]
    M, a = entry["point"]
    seed_cr, seed_ci = float(entry["v1"]["cr"]), float(entry["v1"]["ci"])
    alt_cr, alt_ci = float(entry["v3_nominal"]["cr"]), float(entry["v3_nominal"]["ci"])
    sett = campaign.SolverSettings(
        str(nominal["id"]), float(nominal["extent"]), float(nominal["matching_y"]),
        float(nominal["max_step"]), float(nominal["rtol"]), float(nominal["atol"]),
    )

    def objective_at(cr, ci, sc):
        obj = campaign.RootObjective(
            Mach=M, alpha=a, settings=sett,
            method=str(prod.get("method", "DOP853")),
            parameterization="linear_ci", direct_ci_scale=sc,
        )
        val = obj(np.asarray([cr, ci / sc], dtype=float))
        return [finite_float(x) for x in val], int(obj.integration_failures)

    scale = max(seed_ci, float(prod.get("direct_ci_scale_floor", 1e-4)))
    direct = []
    for label, cr, ci in (("L50_seed", seed_cr, seed_ci), ("V3_failed_nominal", alt_cr, alt_ci)):
        for repeat in range(3):
            vals, failures = objective_at(cr, ci, scale)
            direct.append({"label": label, "repeat": repeat, "cr": cr, "ci": ci,
                           "residual_kappa": vals[0], "residual_q": vals[1],
                           "norm": finite_float(np.linalg.norm(vals)),
                           "integration_failures": failures})
    print(f"[task {i}] direct residuals: " + ", ".join(f"{d['label']}={d['norm']:.3e}" for d in direct if d["repeat"] == 0), flush=True)

    # Local 2x2 finite-difference Jacobian in physical (cr, ci) variables.
    # Numerical conditioning is reported; no assumption of smoothness is made.
    jac = []
    for hcr, hci_rel in ((1e-6, 1e-3), (1e-6, 1e-2), (1e-5, 2e-2)):
        hci = seed_ci * hci_rel
        frp,_ = objective_at(seed_cr+hcr, seed_ci, scale)
        frm,_ = objective_at(seed_cr-hcr, seed_ci, scale)
        fip,_ = objective_at(seed_cr, seed_ci+hci, scale)
        fim,_ = objective_at(seed_cr, seed_ci-hci, scale)
        arr = np.column_stack(((np.array(frp)-np.array(frm))/(2*hcr),
                               (np.array(fip)-np.array(fim))/(2*hci)))
        singular_values = np.linalg.svd(arr, compute_uv=False)
        jac.append({"delta_cr": hcr, "delta_ci": hci,
                    "jacobian": arr.tolist(),
                    "singular_values": singular_values.tolist(),
                    "condition_number": finite_float(singular_values[0]/max(singular_values[-1], 1e-300))})

    # Refit the same nominal ODE setting with different optimizer finite-difference
    # steps and warm seeds. All attempts retained; none are relabelled as certificates.
    requests = [
        ("seed_L50_default", seed_cr, seed_ci, 0.001),
        ("seed_L50_large_fd", seed_cr, seed_ci, 0.02),
        ("seed_L50_medium_fd", seed_cr, seed_ci, 0.005),
        ("seed_L50_large_fd_repeat", seed_cr, seed_ci, 0.02),
        ("seed_V3_nominal_large_fd", alt_cr, alt_ci, 0.02),
        ("seed_ci_plus_0p2pct_large_fd", seed_cr, seed_ci*1.002, 0.02),
        ("seed_ci_minus_0p2pct_large_fd", seed_cr, seed_ci*0.998, 0.02),
    ]
    attempts = []
    for label, cr, ci, step in requests:
        this_cfg = dict(prod, linear_ci_diff_step=step, max_nfev=max(int(prod.get("max_nfev",100)),200))
        attempt = {"name": label, "seed_cr": cr, "seed_ci": ci,
                   "linear_ci_diff_step": step, "optimizer_max_nfev": this_cfg["max_nfev"]}
        try:
            res = campaign.solve_once(Mach=M, alpha=a, seed_cr=cr, seed_ci=ci,
                                      settings=sett, config=this_cfg,
                                      parameterization="linear_ci")
            attempt.update({key: res[key] for key in (
                "accepted", "optimizer_success", "optimizer_status", "optimizer_message",
                "optimizer_nfev", "objective_calls", "integration_failures", "cr", "ci",
                "residual_norm", "delta_kappa", "delta_q", "active_lower_ci", "active_upper_ci",
                "parameterization")})
            attempt["delta_c_vs_L50"] = abs(complex(float(res["cr"])-seed_cr, float(res["ci"])-seed_ci))
            attempt["relative_ci_vs_L50"] = abs(float(res["ci"])-seed_ci)/seed_ci
            attempt["diagnostic_pass"] = bool(res["accepted"] and res["optimizer_success"] and
                                              float(res["residual_norm"])<=1e-8 and
                                              attempt["delta_c_vs_L50"]<=1e-5)
        except Exception as exc:
            attempt.update({"diagnostic_pass": False, "error": f"{type(exc).__name__}: {exc}"})
        attempts.append(attempt)
        print(f"[task {i}] {label}: ok={attempt['diagnostic_pass']} residual={attempt.get('residual_norm')} nfev={attempt.get('optimizer_nfev')} message={attempt.get('optimizer_message','ERROR')}",flush=True)
    payload = {
        "version": "KH_SUP_P1_NOMINAL_DIAG_V4", "status": "DIAGNOSTIC_ONLY_NOT_REF2000_CERTIFICATE",
        "utc": datetime.now(timezone.utc).isoformat(),
        "task_index": i, "Mach": M, "alpha": a, "source_code": str((p1/'code').resolve()),
        "strict_L50_seed": {"cr": seed_cr,"ci": seed_ci},
        "nominal_ode_settings": nominal, "production_parameters": {
            "direct_ci_switch": prod.get("direct_ci_switch"),
            "linear_ci_diff_step": prod.get("linear_ci_diff_step"),
            "max_nfev": prod.get("max_nfev"), "optimizer_xtol": prod.get("optimizer_xtol"),
            "optimizer_gtol": prod.get("optimizer_gtol")},
        "v3_nominal": {"accepted": entry["v3_nominal"].get("accepted"),
                        "residual_norm": entry["v3_nominal"].get("residual_norm"),
                        "optimizer_status": entry["v3_nominal"].get("optimizer_status"),
                        "optimizer_message": entry["v3_nominal"].get("optimizer_message")},
        "direct_evaluations": direct, "jacobian_probes": jac, "attempts": attempts,
        "any_recovered": any(a.get("diagnostic_pass",False) for a in attempts),
        "all_attempts_certified": False,
        "scientific_caveat": "Warm-start nominal re-optimization only. Diagnostic pass does not erase failed V3 runs or certify the branch or modes."
    }
    task_out.mkdir(parents=True, exist_ok=False)
    with result_path.open('x', encoding='utf8') as f:
        f.write(emit_json(payload))
    print("[WROTE]",result_path)
    return 0


def summary(out: Path):
    for i in TASKS:
        p = out / "results" / f"task_{i:03d}" / "NOMINAL_DIAG_V4.json"
        if not p.exists():
            print(f"task {i}: PENDING")
            continue
        data = json.loads(p.read_text())
        print(f"task {i}: M={data['Mach']}, alpha={data['alpha']} recovered={data['any_recovered']}")
        for a in data["attempts"]:
            print(f"  {a['name']}: diagnostic_pass={a['diagnostic_pass']}, residual={a.get('residual_norm')}, "
                  f"nfev={a.get('optimizer_nfev')}, |dc|={a.get('delta_c_vs_L50')}")
        print("  Jacobian cond:",[(x['delta_ci'],x['condition_number']) for x in data['jacobian_probes']])
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p1',required=True,type=Path)
    ap.add_argument('--v3',required=True,type=Path)
    ap.add_argument('--output-dir',required=True,type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--task-index',type=int)
    g.add_argument('--summarize',action='store_true')
    args=ap.parse_args()
    p1=args.p1.resolve(); v3=args.v3.resolve(); out=args.output_dir.resolve()
    if out==p1 or out==v3 or p1 in out.parents or v3 in out.parents:
        raise RuntimeError("Output must be outside frozen P1 and V3")
    if args.summarize: return summary(out)
    prior,prod,nominal,campaign=setup(p1,v3)
    print("[OK] frozen source checksums, P1 imports and V3 references")
    if args.preflight:
        print("[OK] V4 preflight passed; NO solves executed")
        return 0
    if args.task_index not in TASKS:
        raise ValueError("task-index must be 1 or 2")
    return analyze(p1,v3,out,args.task_index)

if __name__ == '__main__':
    try: raise SystemExit(main())
    except Exception as exc:
        print('[ERROR]',type(exc).__name__,str(exc),file=sys.stderr)
        raise SystemExit(1)
