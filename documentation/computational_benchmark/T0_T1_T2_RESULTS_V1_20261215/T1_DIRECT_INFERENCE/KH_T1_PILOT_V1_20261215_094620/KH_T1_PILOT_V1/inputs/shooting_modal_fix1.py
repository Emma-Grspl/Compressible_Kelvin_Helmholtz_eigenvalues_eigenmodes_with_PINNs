#!/usr/bin/env python3
import os
import sys
import csv
import json
import math
import time
import hashlib
import argparse
import statistics
import importlib.util
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

A = Path(os.environ["KH_ARTICLE"])
O = Path(os.environ["KH_SHOOT"])
P = Path(os.environ["KH_PROJECT"])

OUT = O / "MODAL_RESULTS_FIX1_V1"
PLAN = O / "MANIFESTS/MODAL_PLAN_V1.json"

ROOTS = O / "ROOT_RESULTS_V1/full"
SPEC = O / "COMPARATIVE_RESULTS/SPECTRAL_FIX1_V1"

REFROOT = P / "references/CLASSICAL_REF2000_REBUILD_FIX1_20261205"

SR = (
    P / "experiments/stage4_expert_tuning/experiments"
    / "S4AB_SEEDROBUST_N120_N125_N127_REF2000_V1_20261115"
    / "code/s4ab_seedrobust_ref2000_v1.py"
)

S8 = Path.home() / "kh_sup_n120_composite_modal_s8_v1.py"

EXPECTED = {
    "PINN_SEEDED_REFERENCE": 1952,
    "PINN_SEEDED_SEED_2345": 1960,
    "PINN_SEEDED_SEED_3456": 1966,
    "RANDOM_11939": 1082,
    "RANDOM_24471": 1013,
    "RANDOM_39077": 1000
}

def req(ok, msg):
    if not ok:
        raise RuntimeError("STOP: " + msg)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def pin(p):
    p = Path(p).resolve()
    req(p.is_file(), f"Missing file {p}")
    return {"path": str(p), "sha256": sha(p)}

def verify(item):
    p = Path(item["path"])
    req(p.is_file(), f"Missing file {p}")
    req(sha(p) == item["sha256"], f"SHA drift {p}")
    return p

def load(p):
    return json.loads(Path(p).read_text())

def save(p, data):
    with Path(p).open("x") as f:
        json.dump(
            data, f, indent=2,
            sort_keys=True, allow_nan=False
        )
        f.write("\n")

def readcsv(p):
    with Path(p).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def writecsv(p, rows):
    fields = sorted({k for r in rows for k in r})
    with Path(p).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def module(p, name):
    s = importlib.util.spec_from_file_location(name, p)
    req(s is not None and s.loader is not None,
        "Module import failed")
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m

def truth(v):
    v = str(v).strip().lower()
    req(v in ("true", "false", "1", "0"),
        "Invalid boolean")
    return v in ("true", "1")

def canonical(x):
    return json.dumps(x, sort_keys=True, default=str)

# =====================================================
# Historical reconstruction runtime.
# =====================================================

def runtime():

    req(
        sha(SR) ==
        "66143ba47ce65e0b58bdd4bfa775360da2953eac575b804e9883653cb98abeac",
        "Historical runtime SHA drift"
    )

    req(
        sha(S8) ==
        "9307c878db0c3b228f8f173036d6fc127be0787cd8a651b5a38505ac57b2344d",
        "S8 source SHA drift"
    )

    sr = module(SR, "historical_modal_runtime")

    _, _, _, _, _, v2, science, _ = sr.build_context()

    config, audit, modal, prod = science

    scorer = module(S8, "historical_s8_constants")

    req(int(scorer.NGRID) == 241, "S8 grid drift")

    settings = [
        s for s in config["modal_settings"]
        if s["id"] in ("modal_nominal", "modal_strict")
    ]

    req(
        {s["id"] for s in settings} ==
        {"modal_nominal", "modal_strict"},
        "Missing historical modal settings"
    )

    identity = {
        "sr": pin(SR),
        "s8": pin(S8),
        "v2": pin(v2.__file__),
        "audit": pin(audit.__file__),
        "modal": pin(modal.__file__),
        "modal_settings": json.loads(canonical(settings)),
        "audit_config": json.loads(canonical(config)),
        "production_config": json.loads(canonical(prod)),
        "ngrid": int(scorer.NGRID)
    }

    return v2, science, identity

# =====================================================
# Prepare from frozen roots and spectral results.
# =====================================================

def prepare():

    req(not PLAN.exists(), "Plan already exists")
    req(not OUT.exists(), "Modal outputs already exist")

    rootreport = load(ROOTS / "REPORT.json")
    rootpath = verify(rootreport["all_roots"])

    req(
        sha(rootpath) ==
        "77ae243e6720b9c9a6bfe57a4e4530894de6f622e37044b1c6ba7e4f80e0e4ac",
        "Frozen roots SHA drift"
    )

    spec_report = load(SPEC / "SPECTRAL_REPORT.json")

    req(
        spec_report["source_root_sha256"] == sha(rootpath),
        "Spectral provenance mismatch"
    )

    specpath = SPEC / "POINTWISE_SPECTRAL_12000.csv"

    rows = readcsv(specpath)

    roots = {}

    for line in rootpath.read_text().splitlines():

        r = json.loads(line)

        key = (r["configuration"], r["target_id"])

        req(key not in roots, "Duplicate root identity")

        roots[key] = r

    req(len(rows) == len(roots) == 12000,
        "Incomplete root matrix")

    groups = defaultdict(list)

    for i, r in enumerate(rows):

        key = (r["configuration"], r["target_id"])
        old = roots[key]

        req(
            truth(r["root_converged"]) ==
            old["root_converged"],
            "Convergence flag drift"
        )

        req(r["parent"] == old["parent"],
            "Parent drift")

        if old["root_converged"]:

            for k in ("cr_pred", "ci_pred"):
                req(
                    float(r[k]) == old[k],
                    "Frozen root drift"
                )

        groups[r["configuration"]].append(i)

    req(set(groups) == set(EXPECTED),
        "Configuration drift")

    jobs = []
    pilots = []

    for name, indices in sorted(groups.items()):

        req(len(indices) == 2000, "Invalid target count")

        converged = [
            i for i in indices
            if truth(rows[i]["root_converged"])
        ]

        req(
            len(converged) == EXPECTED[name],
            "Convergence count mismatch"
        )

        # Representative roots spanning the range of ci.
        # Pilot selection does not use reference errors.
        ordered = sorted(
            converged,
            key=lambda i: float(rows[i]["ci_pred"])
        )

        chosen = [
            ordered[0],
            ordered[len(ordered)//4],
            ordered[len(ordered)//2],
            ordered[3*len(ordered)//4],
            ordered[-1]
        ]

        pilots.append({
            "index": len(pilots),
            "configuration": name,
            "rows": chosen
        })

        for start in range(0, len(indices), 50):

            jobs.append({
                "index": len(jobs),
                "configuration": name,
                "rows": indices[start:start+50]
            })

    _, _, identity = runtime()

    print("RECONSTRUCTOR", identity["modal"])
    print("HISTORICAL_CERTIFIER", identity["v2"])

    print(
        "MODAL_SETTINGS",
        json.dumps(identity["modal_settings"], indent=2)
    )

    refpath = REFROOT / "REF2000_CLASSICAL_2000.csv"

    req(
        sha(refpath) ==
        "c582927eadcf6c66dac6bcfb4c6476aa18683a656a9ec1578a7ace3f0f65fdcf",
        "FIX1 reference drift"
    )

    OUT.mkdir()

    (OUT / "pilot").mkdir()
    (OUT / "full").mkdir()

    save(PLAN, {
        "script": pin(Path(__file__)),
        "root_source": pin(rootpath),
        "spectral_source": pin(specpath),
        "spectral_report": pin(SPEC / "SPECTRAL_REPORT.json"),
        "reference": pin(refpath),
        "runtime": identity,
        "jobs": jobs,
        "pilots": pilots,
        "n_attempts": 12000,
        "n_reconstructions": 8973,
        "n_full_jobs": len(jobs),
        "n_pilot_jobs": len(pilots),
        "root_refinement_allowed": False,
        "reference_used_for_reconstruction": False
    })

    print("FULL_JOBS", len(jobs))
    print("PILOT_JOBS", len(pilots))
    print("PILOT_ROOTS", sum(len(j["rows"]) for j in pilots))
    print("MODAL_PREPARE_PASS 8973")

def getplan():

    p = load(PLAN)

    for key in (
        "script", "spectral_source",
        "spectral_report", "reference"
    ):
        verify(p[key])

    for key in ("sr", "s8", "v2", "audit", "modal"):
        verify(p["runtime"][key])

    return p

# =====================================================
# Recover native strict pressure and physical derivative.
# No root optimization is performed here.
# =====================================================

def reconstruct(v2, science, row):

    _, _, modal, _ = science

    original = modal.reconstruct_mode

    captured = {}

    def capture(*args, **kwargs):

        arrays, metrics = original(*args, **kwargs)

        setting = kwargs["config"]["id"]

        captured[setting] = arrays

        return arrays, metrics

    modal.reconstruct_mode = capture

    try:

        # No REF2000 eigenvalues or modes passed.
        physical = pd.Series({
            "Mach": float(row["Mach"]),
            "alpha": float(row["alpha"]),
            "cr": float(row["cr_pred"]),
            "ci": float(row["ci_pred"])
        })

        y, p, discrepancy = v2.classical_mode(
            physical, science
        )

    finally:
        modal.reconstruct_mode = original

    req("modal_strict" in captured,
        "Strict arrays were not captured")

    arr = captured["modal_strict"]

    y = np.asarray(y, float).reshape(-1)
    p = np.asarray(p, complex).reshape(-1)

    # Native derivative preferred.
    # Otherwise use the exact Riccati identity p'=gamma*p.
    if "pprime" in arr:

        dp = np.asarray(arr["pprime"], complex)

    elif {"pprime_real", "pprime_imag"}.issubset(arr):

        dp = (
            np.asarray(arr["pprime_real"], float)
            + 1j*np.asarray(arr["pprime_imag"], float)
        )

    elif {"kappa", "q"}.issubset(arr):

        gamma = (
            np.asarray(arr["kappa"], float)
            + 1j*np.asarray(arr["q"], float)
        ).reshape(-1)

        dp = gamma*p

    elif "gamma" in arr:

        dp = np.asarray(arr["gamma"], complex).reshape(-1)*p

    else:

        raise KeyError(
            "No certified derivative representation: "
            + str(list(arr.keys()))
        )

    dp = dp.reshape(-1)

    req(len(y) == len(p) == len(dp),
        "Native modal size mismatch")

    req(
        np.isfinite(y).all()
        and np.isfinite(p).all()
        and np.isfinite(dp).all(),
        "Nonfinite classical mode"
    )

    req(np.all(np.diff(y) > 0),
        "Invalid classical grid")

    req(y[0] <= -12 and y[-1] >= 12,
        "Classical mode misses S8 window")

    grid = np.linspace(-12, 12, 241)

    pp = (
        np.interp(grid, y, p.real)
        + 1j*np.interp(grid, y, p.imag)
    )

    dd = (
        np.interp(grid, y, dp.real)
        + 1j*np.interp(grid, y, dp.imag)
    )

    return pp, dd, float(discrepancy)

# =====================================================
# Apply the historical S8 reference mask and metrics.
# =====================================================

def score(pp, dp, refpath):

    with np.load(refpath, allow_pickle=False) as z:

        y = np.asarray(z["y"], float)

        p = (
            np.asarray(z["p_real"], float)
            + 1j*np.asarray(z["p_imag"], float)
        )

        k = np.asarray(z["kappa"], float)
        q = np.asarray(z["q"], float)

    req(
        np.isfinite(y).all()
        and np.all(np.diff(y) > 0),
        "Invalid reference grid"
    )

    req(y[0] <= -12 and y[-1] >= 12,
        "Reference misses S8 window")

    grid = np.linspace(-12, 12, 241)

    pr = (
        np.interp(grid, y, p.real)
        + 1j*np.interp(grid, y, p.imag)
    )

    dr = pr*(
        np.interp(grid, y, k)
        + 1j*np.interp(grid, y, q)
    )

    mask = np.abs(pr) >= .02*np.max(np.abs(p))

    n = int(mask.sum())

    req(n >= 32, "Uncertified S8 reference mask")

    a = pp[mask]
    b = pr[mask]

    c = dp[mask]
    d = dr[mask]

    req(
        min(np.linalg.norm(x) for x in (a,b,c,d)) > 0,
        "Degenerate modal comparison"
    )

    align = np.vdot(a,b)/np.vdot(a,a)

    e = float(
        np.linalg.norm(align*a-b)/np.linalg.norm(b)
    )

    op = float(
        abs(np.vdot(a,b)) /
        (np.linalg.norm(a)*np.linalg.norm(b))
    )

    od = float(
        abs(np.vdot(c,d)) /
        (np.linalg.norm(c)*np.linalg.norm(d))
    )

    req(all(math.isfinite(x) for x in (e,op,od)),
        "Nonfinite modal scores")

    return {
        "p_rel_l2": e,
        "p_overlap": op,
        "dp_overlap": od,
        "mask_n": n,
        "modal_pass": int(
            e <= .35 and op >= .9 and od >= .8
        )
    }

# =====================================================
# Evaluate one chunk.
# =====================================================

def worker(phase, index):

    plan = getplan()

    if phase == "full":
        req(
            (OUT / "pilot/REPORT.json").is_file(),
            "Pilot report missing"
        )

    task = plan[
        "pilots" if phase == "pilot" else "jobs"
    ][index]

    rows = readcsv(verify(plan["spectral_source"]))

    refs = {
        r["target_id"]: r
        for r in readcsv(verify(plan["reference"]))
    }

    v2, science, identity = runtime()

    req(
        canonical(identity) == canonical(plan["runtime"]),
        "Historical reconstruction runtime drift"
    )

    folder = OUT / phase / f"TASK_{index:04d}"

    req(not folder.exists(), "Task already exists")

    folder.mkdir()

    result = []
    mode_ids = []
    pressures = []
    derivatives = []

    for i in task["rows"]:

        row = dict(rows[i])

        tid = row["target_id"]

        req(
            row["configuration"] == task["configuration"],
            "Configuration mismatch"
        )

        converged = truth(row["root_converged"])

        row.update({
            "modal_status": "NO_CONVERGED_ROOT",
            "modal_pass": "",
            "p_rel_l2": "",
            "p_overlap": "",
            "dp_overlap": "",
            "mask_n": "",
            "nominal_strict_discrepancy": "",
            "modal_seconds": 0.0,
            "joint_pass": 0,
            "modal_error": "",
            "modal_cpu_model": ""
        })

        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                row["modal_cpu_model"] = line.split(":",1)[1].strip()
                break

        if converged:

            t0 = time.perf_counter()

            try:

                pp, dp, discrepancy = reconstruct(
                    v2, science, row
                )

            except RuntimeError as exc:

                row["modal_seconds"] = time.perf_counter()-t0

                row["modal_status"] = (
                    "RECONSTRUCTION_NOT_CERTIFIED"
                )

                row["modal_error"] = repr(exc)

            else:

                row["modal_seconds"] = time.perf_counter()-t0

                # Reference loaded only after reconstruction.
                ref = refs[tid]

                refpath = REFROOT / ref["mode_file"]

                req(
                    refpath.resolve().is_relative_to(
                        REFROOT.resolve()
                    ),
                    "Reference path escaped root"
                )

                req(
                    sha(refpath) == ref["mode_sha256"]
                    == row["mode_sha256"],
                    "Reference mode SHA mismatch"
                )

                row.update(score(pp, dp, refpath))

                row["modal_status"] = "EVALUATED"

                row["nominal_strict_discrepancy"] = discrepancy

                row["joint_pass"] = int(
                    int(row["s5_pass"])
                    and row["modal_pass"]
                )

                mode_ids.append(tid)
                pressures.append(pp)
                derivatives.append(dp)

        row["total_pipeline_seconds"] = (
            float(row["spectral_pipeline_seconds"])
            + row["modal_seconds"]
        )

        result.append(row)

        print(
            "MODAL_RESULT",
            row["configuration"], tid,
            row["modal_status"],
            "S5", row["s5_pass"],
            "S8", row["modal_pass"],
            "JOINT", row["joint_pass"],
            "SECONDS", round(row["modal_seconds"], 3),
            flush=True
        )

    # Keep compact complex fields on the exact scoring grid.
    modes = folder / "MODES_S8_GRID.npz"

    np.savez_compressed(
        modes,
        target_id=np.asarray(mode_ids, dtype=str),
        y=np.linspace(-12, 12, 241),
        p=np.asarray(pressures, complex).reshape(-1,241),
        pprime=np.asarray(derivatives, complex).reshape(-1,241)
    )

    pointwise = folder / "POINTWISE.csv"

    writecsv(pointwise, result)

    save(folder / "COMPLETE.json", {
        "phase": phase,
        "index": index,
        "configuration": task["configuration"],
        "n": len(result),
        "n_evaluated": sum(
            r["modal_status"] == "EVALUATED" for r in result
        ),
        "plan_sha256": sha(PLAN),
        "pointwise": pin(pointwise),
        "modes": pin(modes)
    })

    print(
        "MODAL_TASK_PASS", phase, index,
        "N", len(result),
        "EVALUATED",
        sum(r["modal_status"] == "EVALUATED" for r in result)
    )

# =====================================================
# Final statistics. Unknown modes remain explicit.
# =====================================================

def stats(x):

    if not x:
        return None

    x = np.asarray(x, float)

    return {
        "n": len(x),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "min": float(np.min(x)),
        "max": float(np.max(x))
    }

def summarize(rows):

    n = len(rows)

    evaluated = [
        r for r in rows if r["modal_status"] == "EVALUATED"
    ]

    unknown = [
        r for r in rows
        if r["modal_status"] == "RECONSTRUCTION_NOT_CERTIFIED"
    ]

    no_root = sum(
        r["modal_status"] == "NO_CONVERGED_ROOT" for r in rows
    )

    req(len(evaluated)+len(unknown)+no_root == n,
        "Incomplete modal status classification")

    s5 = sum(int(r["s5_pass"]) for r in rows)

    s8 = sum(int(r["modal_pass"]) for r in evaluated)

    joint = sum(int(r["joint_pass"]) for r in rows)

    successful = [r for r in rows if int(r["joint_pass"])]

    upper = joint + sum(int(r["s5_pass"]) for r in unknown)

    categories = Counter()

    for r in rows:

        if r["modal_status"] != "EVALUATED":
            categories[r["modal_status"]] += 1
        else:
            a = int(r["s5_pass"])
            b = int(r["modal_pass"])
            categories[f"S5_{a}_S8_{b}"] += 1

    timing = {}

    for label, local in (
        ("all_attempts", rows),
        ("joint_successful", successful)
    ):

        timing[label] = {
            k: stats([float(r[k]) for r in local])
            for k in (
                "spectral_pipeline_seconds",
                "modal_seconds",
                "total_pipeline_seconds",
                "n_objective_calls"
            )
        }

    return {
        "n": n,
        "s5_pass": s5,
        "s8_confirmed": s8,
        "joint_confirmed": joint,
        "n_modal_evaluated": len(evaluated),
        "n_modal_uncertified": len(unknown),
        "n_no_root": no_root,
        "s5_pct": 100*s5/n,
        "s8_confirmed_pct": 100*s8/n,
        "joint_confirmed_pct": 100*joint/n,
        "joint_upper_bound_pct": 100*upper/n,
        "categories": dict(categories),
        "timing": timing,
        "modal_metrics": {
            k: stats([float(r[k]) for r in evaluated])
            for k in ("p_rel_l2", "p_overlap", "dp_overlap")
        },
        "modal_cpu_models": dict(Counter(
            r["modal_cpu_model"] for r in rows
        ))
    }

def report(phase):

    plan = getplan()

    jobs = plan["pilots" if phase == "pilot" else "jobs"]

    allrows = []

    for task in jobs:

        folder = OUT / phase / f"TASK_{task['index']:04d}"

        cert = load(folder / "COMPLETE.json")

        req(cert["plan_sha256"] == sha(PLAN),
            "Worker plan drift")

        req(cert["phase"] == phase,
            "Worker phase drift")

        req(cert["index"] == task["index"],
            "Worker identity drift")

        rows = readcsv(verify(cert["pointwise"]))

        verify(cert["modes"])

        req(len(rows) == len(task["rows"]) == cert["n"],
            "Incomplete worker")

        allrows.extend(rows)

    keys = {
        (r["configuration"], r["target_id"])
        for r in allrows
    }

    req(len(keys) == len(allrows),
        "Duplicate modal evaluation")

    groups = defaultdict(list)

    for r in allrows:
        groups[r["configuration"]].append(r)

    summary = {
        name: summarize(rows)
        for name, rows in sorted(groups.items())
    }

    if phase == "pilot":

        req(
            all(s["n_modal_evaluated"] > 0
                for s in summary.values()),
            "No certified modal evaluation in one pilot group"
        )

    else:

        req(len(allrows) == 12000,
            "Incomplete final campaign")

        req(
            sum(
                s["n_modal_evaluated"]
                + s["n_modal_uncertified"]
                for s in summary.values()
            ) == 8973,
            "Converged root coverage drift"
        )

        req(
            all(s["n"] == 2000 for s in summary.values()),
            "Incomplete configuration"
        )

    per_parent = []

    for name, rows in sorted(groups.items()):

        local = defaultdict(list)

        for r in rows:
            local[r["parent"]].append(r)

        for parent, items in sorted(local.items()):

            s = summarize(items)

            per_parent.append({
                "configuration": name,
                "parent": parent,
                "n": s["n"],
                "s5_pass": s["s5_pass"],
                "s8_confirmed": s["s8_confirmed"],
                "joint_confirmed": s["joint_confirmed"],
                "modal_uncertified": s["n_modal_uncertified"]
            })

    methods = {}

    for label, prefix in (
        ("RANDOM_SHOOTING", "RANDOM_"),
        ("PINN_SEEDED_SHOOTING", "PINN_SEEDED_")
    ):

        names = [k for k in summary if k.startswith(prefix)]

        values = [
            summary[k]["joint_confirmed_pct"] for k in names
        ]

        methods[label] = {
            "joint_values_pct": values,
            "joint_mean_pct": statistics.mean(values),
            "joint_sample_std_pp": statistics.stdev(values)
        }

    dest = OUT / phase

    writecsv(dest / "ALL_POINTWISE.csv", allrows)

    writecsv(dest / "SUMMARY_PER_PINN.csv", per_parent)

    save(dest / "REPORT.json", {
        "phase": phase,
        "n": len(allrows),
        "summaries": summary,
        "method_summary": methods,
        "pointwise": pin(dest / "ALL_POINTWISE.csv"),
        "per_parent": pin(dest / "SUMMARY_PER_PINN.csv"),
        "root_values_modified": False,
        "additional_root_search": False,
        "unknown_modal_results_retained": True
    })

    for name, s in summary.items():

        print(
            name,
            "N", s["n"],
            "S5", s["s5_pass"],
            "S8", s["s8_confirmed"],
            "JOINT", s["joint_confirmed"],
            "MODAL_UNKNOWN", s["n_modal_uncertified"],
            "JOINT_PCT", s["joint_confirmed_pct"],
            "TOTAL_P50",
            s["timing"]["all_attempts"]
             ["total_pipeline_seconds"]["median"]
        )

        print("CATEGORIES", s["categories"])

    print("METHOD_SUMMARY", json.dumps(methods, indent=2))

    print("MODAL_REPORT_PASS", phase, len(allrows))

def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--stage",
        choices=("prepare", "worker", "report"),
        required=True
    )

    p.add_argument("--phase", choices=("pilot","full"))
    p.add_argument("--index", type=int)

    args = p.parse_args()

    if args.stage == "prepare":
        prepare()
    elif args.stage == "worker":
        worker(args.phase, args.index)
    else:
        report(args.phase)

if __name__ == "__main__":
    main()
