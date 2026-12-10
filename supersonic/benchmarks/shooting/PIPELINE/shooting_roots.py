#!/usr/bin/env python3
import os
import sys
import csv
import json
import math
import time
import shutil
import hashlib
import argparse
import subprocess
import importlib.util
import statistics
import platform

from pathlib import Path
from collections import defaultdict, Counter

A = Path(os.environ["KH_ARTICLE"])
O = Path(os.environ["KH_SHOOT"])
P = Path(os.environ["KH_PROJECT"])
H = Path(os.environ["KH_OLD_BENCH"])
R = Path(os.environ["KH_ROBUST"])

CODE = O / "PIPELINE"
ROOTS = O / "ROOT_RESULTS_V1"
PLAN = O / "MANIFESTS/ROOT_PLAN_V1.json"

CHUNK = 50

SEEDS = {11939: 1, 24471: 2, 39077: 3}

EXPECTED = {
    "p1_riccati_physical_v1.py":
        "655695d1fe44b2fd6094292cc587371674a7fc9029751d94943135d93fcad8cf",
    "s4ab_final_4methods_v1_1.py":
        "54d544d65bc61c64423290e7b6f780db34734a596abbc2c6c0bb2eb3bd3397ef"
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

def pin(p):
    p = Path(p).resolve()
    req(p.is_file(), f"Missing file {p}")
    return {"path": str(p), "sha256": sha(p)}

def verify(item):
    p = Path(item["path"])
    req(p.is_file(), f"Missing source {p}")
    req(sha(p) == item["sha256"], f"SHA drift {p}")
    return p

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

def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    req(spec and spec.loader, f"Import failed {path}")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item"):
        return clean(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x

def cpu_identity():
    text = Path("/proc/cpuinfo").read_text()
    for line in text.splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()

# ====================================================
# PREPARE: freeze solver sources and task matrix.
# ====================================================

def prepare():

    designpath = O / "MANIFESTS/BENCHMARK_DESIGN.json"

    req(
        designpath.is_file(),
        "Execute previous block A first"
    )

    req(not PLAN.exists(), "Root plan already exists")
    req(not ROOTS.exists(), "Root results already exist")

    design = load(designpath)

    verify(design["targets"])
    verify(design["attempt_matrix"])
    verify(design["checkpoint_manifest"])

    req(
        design["n_single_start_attempts"] == 12000,
        "Incorrect design budget"
    )

    # Use the exact archived solver and runner.
    historical_sources = {}

    for name, digest in EXPECTED.items():

        src = H / "code" / name
        dst = CODE / name

        req(sha(src) == digest, f"Source drift {src}")

        if not dst.exists():
            shutil.copy2(src, dst)

        req(sha(dst) == digest, f"Copy drift {dst}")

        historical_sources[name] = pin(dst)

    oldmanifest = H / "MANIFEST.json"

    req(
        sha(oldmanifest) ==
        "f945252650b11d975bddf0daa20f083d1edfffe61d19b3dfe7204e25ffcad3a2",
        "Historical manifest drift"
    )

    hist = module(
        CODE / "s4ab_final_4methods_v1_1.py",
        "historical_runner_prepare"
    )

    old = load(oldmanifest)

    req(
        hist.ROOTCFG == old["root_config"],
        "Historical root configuration drift"
    )

    req(hist.SEEDS == {1:11939, 2:24471, 3:39077},
        "Historical RNG seed drift")

    # Exact production package identified in old runner.
    pkg = (
        P / "experiments/baseline/campaign"
        / "p1_calibration_v1/code"
    )

    production = (
        pkg / "scripts/evaluation"
        / "run_dense_supersonic_campaign.py"
    )

    req(
        sha(production) ==
        "cb7f88325e24d8bd4991bd41fd9f5872970e12b815610cc5a873ff0ab2a48564",
        "Historical P1 production source drift"
    )

    base = (
        pkg / "scripts/evaluation"
        / "test_kappa_q_modulus_reconstruction.py"
    )

    req(base.is_file(), "Riccati boundary helper missing")

    # Validate which module the solver actually imports.
    sys.path.insert(0, str(pkg))

    solver = module(
        CODE / "p1_riccati_physical_v1.py",
        "historical_physical_solver_prepare"
    )

    req(
        Path(solver.base.__file__).resolve()
        == base.resolve(),
        "Unexpected boundary helper import"
    )

    basecopy = CODE / base.name

    if not basecopy.exists():
        shutil.copy2(base, basecopy)

    req(sha(basecopy) == sha(base),
        "Boundary helper copy mismatch")

    targets = readcsv(verify(design["targets"]))

    req(len(targets) == 2000, "Incorrect target count")

    req(
        set(targets[0]) ==
        {"target_id", "Mach", "alpha", "parent"},
        "Reference labels present in solver input"
    )

    groups = defaultdict(list)

    for t in targets:
        groups[t["parent"]].append(t)

    req(len(groups) == 17, "Expected 17 routing groups")

    for group in groups.values():
        group.sort(key=lambda t: int(t["target_id"]))

    # Full task: one configuration, one parent, <=50 points.
    jobs = []

    for cfg in design["configurations"]:

        for parent, group in sorted(groups.items()):

            for i in range(0, len(group), CHUNK):

                jobs.append({
                    "index": len(jobs),
                    "configuration": cfg,
                    "parent": parent,
                    "targets": group[i:i+CHUNK]
                })

    req(
        sum(len(j["targets"]) for j in jobs) == 12000,
        "Incorrect full task matrix"
    )

    # Three distinct expert types:
    # ordinary Riccati, direct pressure, baseline.
    pilots = []

    for cfg in design["configurations"]:

        for parent in ("PINN_01", "PINN_02", "PINN_16"):

            group = groups[parent]

            pilots.append({
                "index": len(pilots),
                "configuration": cfg,
                "parent": parent,
                "targets": [group[len(group)//2]]
            })

    models = load(
        verify(design["checkpoint_manifest"])
    )

    req(len(models) == 51, "Incorrect model count")

    for m in models:
        verify(m["checkpoint"])
        verify(m["pipeline"])

    ROOTS.mkdir()

    for name in ("pilot", "full"):
        (ROOTS / name).mkdir()

    plan = {
        "script": pin(Path(__file__)),
        "design": pin(designpath),
        "historical_manifest": pin(oldmanifest),
        "sources": historical_sources,
        "boundary_helper": pin(base),
        "boundary_helper_snapshot": pin(basecopy),
        "package": str(pkg),
        "root_config": hist.ROOTCFG,
        "robustness_script": pin(R / "robustness.py"),
        "robustness_plan": pin(R / "PLAN.json"),
        "checkpoint_manifest":
            design["checkpoint_manifest"],
        "jobs": jobs,
        "pilots": pilots,
        "n_full_attempts": 12000,
        "n_full_jobs": len(jobs),
        "n_pilot_jobs": len(pilots),
        "single_start": True,
        "historical_fallbacks": True,
        "pinn_jitter": False,
        "reference_labels_in_root_input": False
    }

    save(PLAN, plan)

    print("HISTORICAL_SOLVER_SHA_PASS")
    print("BOUNDARY_HELPER", base)
    print("BOUNDARY_HELPER_SHA256", sha(base))
    print("FULL_JOBS", len(jobs))
    print("PILOT_JOBS", len(pilots))
    print("FULL_ATTEMPTS", 12000)
    print("ROOT_PREPARE_PASS")

def getplan():
    p = load(PLAN)

    for key in (
        "script", "design",
        "historical_manifest",
        "boundary_helper",
        "boundary_helper_snapshot",
        "robustness_script",
        "robustness_plan",
        "checkpoint_manifest"
    ):
        verify(p[key])

    for item in p["sources"].values():
        verify(item)

    return p

# ====================================================
# PINN seed generation.
# Executed in a separate process to avoid collisions
# between historical Python packages.
# ====================================================

def neural_seeds(plan, job, output):

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    cfg = job["configuration"]
    atlas = cfg["atlas"]
    parent = job["parent"]

    rb = module(
        verify(plan["robustness_script"]),
        "shooting_robustness_runtime"
    )

    rp = load(verify(plan["robustness_plan"]))

    modelinfo = next(
        m for m in rp["models"]
        if m["parent"] == parent
    )

    frozen = load(
        verify(plan["checkpoint_manifest"])
    )

    entry = next(
        m for m in frozen
        if m["atlas"] == atlas and m["parent"] == parent
    )

    checkpoint_path = verify(entry["checkpoint"])

    provenance = load(verify(entry["pipeline"]))

    cfgitem = provenance["configuration"]

    config_path = A / cfgitem["relative_path"]

    req(
        sha(config_path) == cfgitem["sha256"],
        "Frozen configuration SHA drift"
    )

    config = load(config_path)

    trainer = rb.runtime(modelinfo, rp)

    model = trainer.build_model(config)

    ck = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    req(
        ck["config"] == config,
        "Checkpoint configuration drift"
    )

    model.load_state_dict(
        ck["model_state_dict"], strict=True
    )

    model.cpu().eval()

    dtype = next(model.parameters()).dtype

    def predict(target):

        alpha = torch.tensor(
            [[float(target["alpha"])]], dtype=dtype
        )

        mach = torch.tensor(
            [[float(target["Mach"])]], dtype=dtype
        )

        with torch.no_grad():
            cr, ci = model.get_spectrum(alpha, mach)

        return float(cr.item()), float(ci.item())

    # Warmup excluded from per-point timings.
    for _ in range(3):
        predict(job["targets"][0])

    result = []

    for target in job["targets"]:

        t0 = time.perf_counter()

        cr, ci = predict(target)

        dt = time.perf_counter() - t0

        req(
            math.isfinite(cr) and math.isfinite(ci),
            "Nonfinite PINN prediction"
        )

        result.append({
            "target_id": target["target_id"],
            "raw_cr": cr,
            "raw_ci": ci,
            "inference_seconds": dt,
            "checkpoint_sha256":
                entry["checkpoint"]["sha256"]
        })

    save(output, result)

# ====================================================
# Root search: reference-free and identical solver.
# ====================================================

def run_task(phase, index):

    plan = getplan()

    jobs = (
        plan["pilots"]
        if phase == "pilot" else plan["jobs"]
    )

    job = jobs[index]
    req(job["index"] == index, "Job index mismatch")

    folder = ROOTS / phase / f"TASK_{index:04d}"

    req(not folder.exists(), f"Task exists {folder}")

    folder.mkdir()

    configuration = job["configuration"]
    name = configuration["name"]

    print(
        "ROOT_TASK_START", phase, index,
        name, job["parent"],
        "N", len(job["targets"]),
        flush=True
    )

    seedmap = {}

    if configuration["method"] == "PINN_SEEDED_SHOOTING":

        seedfile = folder / "NEURAL_SEEDS.json"

        subprocess.run(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--stage", "seeds",
                "--phase", phase,
                "--index", str(index),
                "--output", str(seedfile)
            ],
            check=True
        )

        seedmap = {
            r["target_id"]: r for r in load(seedfile)
        }

        req(
            len(seedmap) == len(job["targets"]),
            "Incomplete neural seeds"
        )

    sys.path.insert(0, plan["package"])

    hist = module(
        verify(plan["sources"]["s4ab_final_4methods_v1_1.py"]),
        "historical_seed_generator"
    )

    solver = module(
        verify(plan["sources"]["p1_riccati_physical_v1.py"]),
        "physical_riccati_solver"
    )

    req(
        Path(solver.base.__file__).resolve()
        == verify(plan["boundary_helper"]).resolve(),
        "Boundary helper runtime drift"
    )

    config = plan["root_config"]

    req(config == hist.ROOTCFG, "Root configuration drift")

    path = folder / "ROOTS.jsonl.partial"

    n_pass = 0

    with path.open("x") as f:

        for t in job["targets"]:

            tid = t["target_id"]
            M = float(t["Mach"])
            alpha = float(t["alpha"])

            raw_cr = raw_ci = None
            checkpoint_sha = None

            t0 = time.perf_counter()

            if configuration["method"] == "RANDOM_SHOOTING":

                seed_idx = SEEDS[configuration["random_seed"]]

                # Exact historical random distribution and RNG.
                initial = hist.initial_guess(
                    "random_seeded", seed_idx, int(tid)
                )

                scr = initial["seed_cr"]
                sci = initial["seed_ci"]

                projected = False
                inference_s = 0.0

            else:

                pre = seedmap[tid]

                raw_cr = pre["raw_cr"]
                raw_ci = pre["raw_ci"]

                # No jitter. Only admissibility projection.
                scr = min(
                    max(raw_cr, 0.0),
                    math.nextafter(1.2, 0.0)
                )

                sci = min(
                    max(
                        raw_ci,
                        math.nextafter(config["ci_floor"], math.inf)
                    ),
                    config["ci_upper"]
                )

                projected = (
                    scr != raw_cr or sci != raw_ci
                )

                inference_s = pre["inference_seconds"]

                checkpoint_sha = pre["checkpoint_sha256"]

            init_s = time.perf_counter() - t0

            t1 = time.perf_counter()

            # No classical eigenvalue or reference mode
            # is passed to the solver.
            root, attempts = solver.solve_with_fallbacks(
                Mach=M,
                alpha=alpha,
                seed_cr=scr,
                seed_ci=sci,
                config=config
            )

            solve_s = time.perf_counter() - t1

            if root is not None:

                req(root["accepted"], "Unaccepted returned root")
                req(root["cr"] >= 0.0, "Nonphysical cr")
                req(root["ci"] > config["ci_floor"],
                    "Nonphysical ci")
                req(
                    root["residual_norm"]
                    <= config["root_tolerance"],
                    "Root certification failure"
                )

                n_pass += 1

            record = {
                **t,
                "configuration": name,
                "method": configuration["method"],
                "random_seed": configuration["random_seed"],
                "atlas": configuration["atlas"],
                "checkpoint_sha256": checkpoint_sha,
                "raw_pinn_cr": raw_cr,
                "raw_pinn_ci": raw_ci,
                "seed_cr": scr,
                "seed_ci": sci,
                "seed_projected": projected,
                "root_converged": root is not None,
                "cr_pred": root["cr"] if root else None,
                "ci_pred": root["ci"] if root else None,
                "root_residual":
                    root["residual_norm"] if root else None,
                "accepted_root": root,
                "n_starts": 1,
                "n_optimizer_runs": len(attempts),
                "n_optimizer_nfev": sum(
                    x["optimizer_nfev"] for x in attempts
                ),
                "n_objective_calls": sum(
                    x["objective_calls"] for x in attempts
                ),
                "n_integration_failures": sum(
                    x["integration_failures"] for x in attempts
                ),
                "initialization_seconds": init_s,
                "pinn_inference_seconds": inference_s,
                "solve_seconds": solve_s,
                "spectral_pipeline_seconds":
                    init_s + inference_s + solve_s,
                "reference_used_for_root_selection": False,
                "attempts": attempts,
                "hostname": platform.node(),
                "cpu_model": cpu_identity()
            }

            f.write(
                json.dumps(
                    clean(record), allow_nan=False
                ) + "\n"
            )

            f.flush()

            print(
                "ROOT_RESULT", name, tid,
                "PASS" if root else "NO_ROOT",
                "N_OPT", len(attempts),
                "SECONDS", round(solve_s, 3),
                flush=True
            )

    final = folder / "ROOTS.jsonl"
    path.rename(final)

    save(folder / "COMPLETE.json", {
        "phase": phase,
        "index": index,
        "configuration": name,
        "n": len(job["targets"]),
        "n_root_converged": n_pass,
        "plan_sha256": sha(PLAN),
        "pointwise": pin(final)
    })

    print(
        "ROOT_TASK_PASS", phase, index,
        "ROOTS", n_pass, "/", len(job["targets"]),
        flush=True
    )

# ====================================================
# Consolidate numerical root-search outcomes.
# ====================================================

def report(phase):

    plan = getplan()

    jobs = (
        plan["pilots"]
        if phase == "pilot" else plan["jobs"]
    )

    allrows = []

    for job in jobs:

        folder = (
            ROOTS / phase
            / f"TASK_{job['index']:04d}"
        )

        cert = load(folder / "COMPLETE.json")

        req(
            cert["plan_sha256"] == sha(PLAN),
            "Plan identity mismatch"
        )

        req(cert["phase"] == phase, "Phase mismatch")
        req(cert["index"] == job["index"], "Index mismatch")

        rows = [
            json.loads(line)
            for line in verify(cert["pointwise"]).read_text().splitlines()
        ]

        req(
            len(rows) == cert["n"] == len(job["targets"]),
            "Incomplete task"
        )

        req(
            {r["target_id"] for r in rows}
            == {t["target_id"] for t in job["targets"]},
            "Target identity drift"
        )

        req(
            all(r["configuration"] ==
                job["configuration"]["name"] for r in rows),
            "Configuration identity drift"
        )

        req(
            all(r["reference_used_for_root_selection"] is False
                for r in rows),
            "Reference selection violation"
        )

        allrows.extend(rows)

    keys = {
        (r["configuration"], r["target_id"])
        for r in allrows
    }

    req(len(keys) == len(allrows),
        "Duplicate benchmark target")

    if phase == "full":
        req(len(allrows) == 12000, "Incomplete benchmark")

    grouped = defaultdict(list)

    for r in allrows:
        grouped[r["configuration"]].append(r)

    summary = {}

    for name, rows in sorted(grouped.items()):

        n = len(rows)
        converged = sum(r["root_converged"] for r in rows)

        times = sorted(r["solve_seconds"] for r in rows)

        summary[name] = {
            "n": n,
            "numerically_converged": converged,
            "numerical_convergence_pct": 100*converged/n,
            "solve_median_seconds": statistics.median(times),
            "solve_p95_seconds":
                times[math.ceil(.95*n)-1],
            "median_objective_calls": statistics.median(
                r["n_objective_calls"] for r in rows
            ),
            "median_spectral_pipeline_seconds":
                statistics.median(
                    r["spectral_pipeline_seconds"]
                    for r in rows
                ),
            "projected_initializations": sum(
                r["seed_projected"] for r in rows
            ),
            "cpu_models": dict(Counter(
                r["cpu_model"] for r in rows
            ))
        }

        print(name, json.dumps(summary[name]), flush=True)

    out = ROOTS / phase

    combined = out / "ALL_ROOTS.jsonl"

    with combined.open("x") as f:
        for row in allrows:
            f.write(json.dumps(row, allow_nan=False) + "\n")

    # Flat table for direct numerical analysis.
    flat = [
        {
            k: v for k, v in row.items()
            if k not in ("attempts", "accepted_root")
        }
        for row in allrows
    ]

    csvpath = out / "ALL_ROOTS.csv"

    with csvpath.open("x", newline="") as f:

        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)

    save(out / "REPORT.json", {
        "phase": phase,
        "n_attempts": len(allrows),
        "summary": summary,
        "all_roots": pin(combined),
        "flat_csv": pin(csvpath),
        "physical_accuracy_not_yet_assessed": True
    })

    print("ROOT_REPORT_PASS", phase, len(allrows))

def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--stage",
        choices=("prepare", "worker", "seeds", "report"),
        required=True
    )

    p.add_argument("--phase", choices=("pilot", "full"))
    p.add_argument("--index", type=int)
    p.add_argument("--output", type=Path)

    args = p.parse_args()

    if args.stage == "prepare":
        prepare()

    elif args.stage == "worker":
        run_task(args.phase, args.index)

    elif args.stage == "seeds":

        plan = getplan()

        jobs = (
            plan["pilots"]
            if args.phase == "pilot" else plan["jobs"]
        )

        neural_seeds(
            plan, jobs[args.index], args.output
        )

    else:
        report(args.phase)

if __name__ == "__main__":
    main()
