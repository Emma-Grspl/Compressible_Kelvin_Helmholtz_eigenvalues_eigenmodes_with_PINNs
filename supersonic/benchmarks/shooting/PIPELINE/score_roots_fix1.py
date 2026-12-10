#!/usr/bin/env python3
import os
import csv
import json
import math
import hashlib
import statistics
from pathlib import Path
from collections import defaultdict, Counter

A = Path(os.environ["KH_ARTICLE"])
O = Path(os.environ["KH_SHOOT"])

ROOTS = O / "ROOT_RESULTS_V1/full"
OUT = O / "COMPARATIVE_RESULTS/SPECTRAL_FIX1_V1"
TMP = OUT.with_name(OUT.name + ".partial")

EXPECTED = {
    "RANDOM_11939": 1082,
    "RANDOM_24471": 1013,
    "RANDOM_39077": 1000,
    "PINN_SEEDED_REFERENCE": 1952,
    "PINN_SEEDED_SEED_2345": 1960,
    "PINN_SEEDED_SEED_3456": 1966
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

def load(p):
    return json.loads(Path(p).read_text())

def verify(item):
    p = Path(item["path"])
    req(p.is_file(), f"Missing file {p}")
    req(sha(p) == item["sha256"], f"SHA drift {p}")
    return p

def readcsv(p):
    with Path(p).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def writecsv(p, rows):
    fields = sorted({k for r in rows for k in r})
    with Path(p).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def save(p, data):
    with Path(p).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")

def stats(values):
    x = sorted(float(v) for v in values)
    if not x:
        return None

    i = .95 * (len(x)-1)
    lo, hi = math.floor(i), math.ceil(i)

    return {
        "n": len(x),
        "mean": statistics.mean(x),
        "median": statistics.median(x),
        "p95": x[lo] + (i-lo)*(x[hi]-x[lo]),
        "min": x[0],
        "max": x[-1]
    }

req(not OUT.exists(), "Output already exists")
req(not TMP.exists(), "Incomplete previous scoring")

report = load(ROOTS / "REPORT.json")
rootpath = verify(report["all_roots"])

roots = [
    json.loads(line)
    for line in rootpath.read_text().splitlines()
]

req(len(roots) == 12000, "Incomplete root campaign")

refpath = A / "03_REFERENCES/REF2000_CLASSICAL_2000.csv"

req(
    sha(refpath) ==
    "c582927eadcf6c66dac6bcfb4c6476aa18683a656a9ec1578a7ace3f0f65fdcf",
    "Reference SHA drift"
)

refs = readcsv(refpath)
refmap = {r["target_id"]: r for r in refs}

req(len(refs) == len(refmap) == 2000, "Invalid REF2000")

# ----------------------------------------------------
# Direct PINN predictions for paired comparison.
# ----------------------------------------------------

direct = {}

for atlas in ("REFERENCE", "SEED_2345", "SEED_3456"):

    p = (
        A / "04_RESULTS" / atlas
        / "POINTWISE_FIX1_2000.csv"
    )

    rows = readcsv(p)

    direct[atlas] = {
        r["target_id"]: r for r in rows
    }

    req(len(rows) == len(direct[atlas]) == 2000,
        "Incomplete direct atlas")

    req(set(direct[atlas]) == set(refmap),
        "Direct atlas target mismatch")

# ----------------------------------------------------
# Spectral scoring without root modification.
# ----------------------------------------------------

out = []
seen = set()

for r in roots:

    name = r["configuration"]
    tid = r["target_id"]

    req(name in EXPECTED, "Unexpected configuration")

    key = (name, tid)
    req(key not in seen, "Duplicate target")
    seen.add(key)

    ref = refmap[tid]

    M = float(ref["Mach"])
    alpha = float(ref["alpha"])
    cr_ref = float(ref["cr"])
    ci_ref = float(ref["ci"])

    req(abs(float(r["Mach"])-M) <= 1e-10,
        "Mach mismatch")

    req(abs(float(r["alpha"])-alpha) <= 1e-10,
        "Alpha mismatch")

    req(r["n_starts"] == 1, "Start budget drift")

    req(r["reference_used_for_root_selection"] is False,
        "Reference leakage flag")

    converged = r["root_converged"]

    row = {
        k: v for k, v in r.items()
        if k not in ("attempts", "accepted_root")
    }

    row.update({
        "cr_ref": cr_ref,
        "ci_ref": ci_ref,
        "mode_sha256": ref["mode_sha256"],
        "cr_abs_error": None,
        "ci_abs_error": None,
        "cr_relative_error": None,
        "ci_relative_error": None,
        "omega_i_abs_error": None,
        "s5_pass": 0,
        "spectral_status": "NO_CONVERGED_ROOT",
        "modal_status": "PENDING" if converged
                        else "NO_CONVERGED_ROOT",
        "direct_s5_pass": None,
        "direct_joint_pass": None,
        "raw_seed_cr_difference": None,
        "raw_seed_ci_difference": None
    })

    if converged:

        cr = float(r["cr_pred"])
        ci = float(r["ci_pred"])

        req(math.isfinite(cr) and math.isfinite(ci),
            "Nonfinite accepted root")

        req(cr >= 0 and ci > 0,
            "Nonphysical accepted root")

        req(float(r["root_residual"]) <= 1e-8,
            "Residual certification drift")

        er = abs(cr-cr_ref)
        ei = abs(ci-ci_ref)

        rr = er/max(abs(cr_ref), .05)
        ri = ei/max(abs(ci_ref), .05)

        omega = alpha*ei

        ok = (
            er <= .01 and ei <= .01
            and rr <= .10 and ri <= .10
            and omega <= .002
        )

        row.update({
            "cr_abs_error": er,
            "ci_abs_error": ei,
            "cr_relative_error": rr,
            "ci_relative_error": ri,
            "omega_i_abs_error": omega,
            "s5_pass": int(ok),
            "spectral_status":
                "S5_PASS" if ok
                else "CONVERGED_BUT_S5_FAIL"
        })

    if r["atlas"] is not None:

        d = direct[r["atlas"]][tid]

        req(d["parent"] == r["parent"],
            "Direct routing drift")

        req(
            d["checkpoint_sha256"] ==
            r["checkpoint_sha256"],
            "Neural checkpoint identity drift"
        )

        row["direct_s5_pass"] = int(d["s5_pass"])
        row["direct_joint_pass"] = int(d["joint_pass"])

        row["raw_seed_cr_difference"] = abs(
            float(d["cr_pred"]) - r["raw_pinn_cr"]
        )

        row["raw_seed_ci_difference"] = abs(
            float(d["ci_pred"]) - r["raw_pinn_ci"]
        )

    out.append(row)

# ----------------------------------------------------
# Aggregate statistics.
# ----------------------------------------------------

def summarize(rows):

    n = len(rows)

    accepted = [
        r for r in rows if r["root_converged"]
    ]

    successful = [
        r for r in rows if r["s5_pass"]
    ]

    result = {
        "n": n,
        "n_converged": len(accepted),
        "n_s5_pass": len(successful),
        "n_no_root": n-len(accepted),
        "n_converged_s5_fail":
            len(accepted)-len(successful),
        "numerical_pct": 100*len(accepted)/n,
        "s5_pct": 100*len(successful)/n,
        "cpu_models": dict(Counter(
            r["cpu_model"] for r in rows
        ))
    }

    result["errors_conditional_on_convergence"] = {
        k: stats([r[k] for r in accepted])
        for k in (
            "cr_abs_error",
            "ci_abs_error",
            "cr_relative_error",
            "ci_relative_error",
            "omega_i_abs_error"
        )
    }

    timing_fields = (
        "pinn_inference_seconds",
        "initialization_seconds",
        "solve_seconds",
        "spectral_pipeline_seconds",
        "n_objective_calls",
        "n_optimizer_nfev",
        "n_optimizer_runs"
    )

    for label, subset in (
        ("all_attempts", rows),
        ("converged", accepted),
        ("s5_successful", successful)
    ):

        result[label] = {
            k: stats([r[k] for r in subset])
            for k in timing_fields
        }

    if rows[0]["atlas"] is not None:

        transitions = Counter()

        for r in rows:

            before = r["direct_s5_pass"]
            after = r["s5_pass"]

            transitions[f"{before}{after}"] += 1

        result["direct_to_hybrid_s5"] = dict(transitions)

        result["seed_reproduction"] = {
            "max_abs_cr_difference": max(
                r["raw_seed_cr_difference"]
                for r in rows
            ),
            "max_abs_ci_difference": max(
                r["raw_seed_ci_difference"]
                for r in rows
            )
        }

    return result

groups = defaultdict(list)

for r in out:
    groups[r["configuration"]].append(r)

summary = {}
table = []
per_parent = []
per_cpu = []

for name, rows in sorted(groups.items()):

    req(len(rows) == 2000, "Incomplete configuration")

    req(
        {r["target_id"] for r in rows} == set(refmap),
        "Target coverage mismatch"
    )

    s = summarize(rows)

    req(
        s["n_converged"] == EXPECTED[name],
        "Root count drift"
    )

    summary[name] = s

    timing = s["all_attempts"]

    table.append({
        "configuration": name,
        "n": s["n"],
        "numerical_converged": s["n_converged"],
        "numerical_pct": s["numerical_pct"],
        "s5_pass": s["n_s5_pass"],
        "s5_pct": s["s5_pct"],
        "converged_s5_fail": s["n_converged_s5_fail"],
        "no_root": s["n_no_root"],
        "solve_p50_s":
            timing["solve_seconds"]["median"],
        "solve_p95_s":
            timing["solve_seconds"]["p95"],
        "spectral_total_p50_s":
            timing["spectral_pipeline_seconds"]["median"],
        "spectral_total_p95_s":
            timing["spectral_pipeline_seconds"]["p95"],
        "objective_calls_p50":
            timing["n_objective_calls"]["median"]
    })

    parents = defaultdict(list)
    cpus = defaultdict(list)

    for r in rows:
        parents[r["parent"]].append(r)
        cpus[r["cpu_model"]].append(r)

    for parent, local in sorted(parents.items()):

        g = summarize(local)

        per_parent.append({
            "configuration": name,
            "parent": parent,
            "n": g["n"],
            "converged": g["n_converged"],
            "s5_pass": g["n_s5_pass"],
            "converged_s5_fail":
                g["n_converged_s5_fail"],
            "s5_pct": g["s5_pct"]
        })

    for cpu, local in sorted(cpus.items()):

        g = summarize(local)

        per_cpu.append({
            "configuration": name,
            "cpu_model": cpu,
            "n": len(local),
            "converged": g["n_converged"],
            "s5_pass": g["n_s5_pass"],
            "solve_p50_s":
                g["all_attempts"]["solve_seconds"]["median"],
            "spectral_total_p50_s":
                g["all_attempts"]
                 ["spectral_pipeline_seconds"]["median"]
        })

# ----------------------------------------------------
# Compare the three seeds per method.
# ----------------------------------------------------

method_summary = {}

for method, prefix in (
    ("RANDOM_SHOOTING", "RANDOM_"),
    ("PINN_SEEDED_SHOOTING", "PINN_SEEDED_")
):

    labels = sorted(
        k for k in summary if k.startswith(prefix)
    )

    req(len(labels) == 3, "Expected three realizations")

    values = [
        summary[k]["s5_pct"] for k in labels
    ]

    method_summary[method] = {
        "configurations": labels,
        "s5_values_pct": values,
        "s5_mean_pct": statistics.mean(values),
        "s5_sample_std_pp": statistics.stdev(values),
        "n_attempts": sum(
            summary[k]["n"] for k in labels
        ),
        "n_s5_pass": sum(
            summary[k]["n_s5_pass"] for k in labels
        )
    }

req(len(out) == 12000, "Incomplete scoring")
req(len(groups) == 6, "Incomplete configurations")

# ----------------------------------------------------
# Final outputs.
# ----------------------------------------------------

TMP.mkdir()

writecsv(TMP / "POINTWISE_SPECTRAL_12000.csv", out)
writecsv(TMP / "SUMMARY_6_CONFIGURATIONS.csv", table)
writecsv(TMP / "SUMMARY_PER_PINN.csv", per_parent)
writecsv(TMP / "TIMING_PER_CPU_MODEL.csv", per_cpu)

save(TMP / "SPECTRAL_REPORT.json", {
    "protocol": "S5_FIX1_FROZEN_SHOOTING_ROOTS",
    "n_attempts": 12000,
    "source_root_sha256": sha(rootpath),
    "reference_sha256": sha(refpath),
    "summaries": summary,
    "method_summary": method_summary,
    "modal_scoring_pending": True,
    "root_values_modified": False,
    "additional_shooting_launched": False
})

TMP.rename(OUT)

print("\n========== SPECTRAL RESULTS ==========")

for r in table:
    print(json.dumps(r))

print("\n========== METHOD COMPARISON ==========")

print(json.dumps(method_summary, indent=2))

print("\n========== CPU IDENTITIES ==========")

for r in per_cpu:
    print(json.dumps(r))

print("\n========== DIRECT VS HYBRID ==========")

for name, s in summary.items():

    if "direct_to_hybrid_s5" in s:
        print(name)
        print("TRANSITIONS", s["direct_to_hybrid_s5"])
        print("SEED_REPRODUCTION", s["seed_reproduction"])

print("OUTPUT", OUT)
print("SPECTRAL_SCORING_PASS 12000/12000")
print("NO_ROOT_MODIFIED")
print("NO_NEW_SHOOTING")
