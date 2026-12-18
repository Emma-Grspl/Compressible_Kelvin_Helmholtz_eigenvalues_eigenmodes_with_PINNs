#!/usr/bin/env python3
import os
import csv
import json
import math
import time
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import torch

import shooting_roots as sr
import shooting_modal_fix1 as sm

A = Path(os.environ["KH_ARTICLE"])
O = Path(os.environ["KH_SHOOT"])
P = Path(os.environ["KH_PROJECT"])

OUT = O / "DIRECT_TIMING_V1"
PLAN = O / "MANIFESTS/DIRECT_TIMING_PLAN_V1.json"

ATLAS = ["REFERENCE", "SEED_2345", "SEED_3456"]

EXPECTED = {
    "REFERENCE": (1929, 1995, 1924),
    "SEED_2345": (1858, 2000, 1858),
    "SEED_3456": (1877, 1996, 1877)
}

GRID = np.linspace(-12, 12, 241)

req = sr.req
sha = sr.sha
pin = sr.pin
verify = sr.verify
load = sr.load
save = sr.save
readcsv = sr.readcsv

def writecsv(p, rows):
    fields = sorted({k for r in rows for k in r})
    with p.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def stats(x):
    x = np.asarray(x, dtype=float)
    req(len(x) > 0, "Empty timing population")
    return {
        "n": len(x),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "min": float(np.min(x)),
        "max": float(np.max(x))
    }

def prepare():

    req(not OUT.exists(), "Output already exists")
    req(not PLAN.exists(), "Plan already exists")

    rootplan = sr.getplan()

    design = load(verify(rootplan["design"]))

    targets = readcsv(verify(design["targets"]))

    req(len(targets) == 2000, "Invalid target count")

    models = load(
        verify(rootplan["checkpoint_manifest"])
    )

    req(len(models) == 51, "Invalid checkpoint count")

    jobs = []
    direct_sources = {}

    for atlas in ATLAS:

        path = (
            A / "04_RESULTS" / atlas
            / "POINTWISE_FIX1_2000.csv"
        )

        direct_sources[atlas] = pin(path)

        old = readcsv(path)

        req(len(old) == 2000, "Incomplete direct results")

        counts = tuple(
            sum(int(r[k]) for r in old)
            for k in (
                "s5_pass", "modal_pass", "joint_pass"
            )
        )

        req(counts == EXPECTED[atlas],
            "Direct result count drift")

        for parent in (
            f"PINN_{i:02d}" for i in range(1,18)
        ):

            entry = next(
                m for m in models
                if m["atlas"] == atlas
                and m["parent"] == parent
            )

            verify(entry["checkpoint"])
            verify(entry["pipeline"])

            local = [
                t for t in targets
                if t["parent"] == parent
            ]

            req(bool(local), "Empty expert")

            jobs.append({
                "index": len(jobs),
                "atlas": atlas,
                "parent": parent,
                "model": entry,
                "targets": local
            })

    req(len(jobs) == 51, "Incorrect job count")

    req(
        sum(len(j["targets"]) for j in jobs) == 6000,
        "Incorrect inference budget"
    )

    OUT.mkdir()

    ref = P / (
        "references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/"
        "REF2000_CLASSICAL_2000.csv"
    )

    req(
        sha(ref) ==
        "c582927eadcf6c66dac6bcfb4c6476aa18683a656a9ec1578a7ace3f0f65fdcf",
        "Reference drift"
    )

    save(PLAN, {
        "script": pin(Path(__file__)),
        "root_plan": pin(sr.PLAN),
        "modal_scoring_script": pin(Path(sm.__file__)),
        "reference": pin(ref),
        "direct_sources": direct_sources,
        "jobs": jobs,
        "n_jobs": 51,
        "n_inferences": 6000,
        "cpu_threads": 1,
        "grid_n": 241,
        "grid_min": -12,
        "grid_max": 12,
        "warmup": 5,
        "routing_preassigned": True,
        "checkpoint_loading_timed": False,
        "reference_scoring_timed": False,
        "new_training": False,
        "new_shooting": False
    })

    print("DIRECT_TIMING_PREPARE_PASS 51/51")
    print("INFERENCES 6000")

def getplan():
    p = load(PLAN)

    for k in (
        "script", "root_plan",
        "modal_scoring_script", "reference"
    ):
        verify(p[k])

    for item in p["direct_sources"].values():
        verify(item)

    return p

def worker(index):

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    plan = getplan()
    job = plan["jobs"][index]

    req(job["index"] == index, "Job index mismatch")

    atlas = job["atlas"]
    parent = job["parent"]

    cpu = sr.cpu_identity()

    req(
        "Xeon(R) Gold 6248 CPU" in cpu,
        "CPU differs from shooting benchmark: " + cpu
    )

    rootplan = sr.getplan()

    rb = sr.module(
        verify(rootplan["robustness_script"]),
        "direct_timing_robustness_runtime"
    )

    rp = load(verify(rootplan["robustness_plan"]))

    modelinfo = next(
        m for m in rp["models"]
        if m["parent"] == parent
    )

    entry = job["model"]

    provenance = load(verify(entry["pipeline"]))

    cfgitem = provenance["configuration"]
    cfgpath = A / cfgitem["relative_path"]

    req(sha(cfgpath) == cfgitem["sha256"],
        "Frozen configuration drift")

    cfg = load(cfgpath)

    # Reuse the model-loading runtime already validated
    # for the 6000 PINN-seeded shooting attempts.
    trainer = rb.runtime(modelinfo, rp)

    model = trainer.build_model(cfg)

    ck = torch.load(
        verify(entry["checkpoint"]),
        map_location="cpu",
        weights_only=False
    )

    req(ck["config"] == cfg,
        "Checkpoint configuration drift")

    model.load_state_dict(
        ck["model_state_dict"], strict=True
    )

    model.cpu().eval()

    dtype = next(model.parameters()).dtype

    # Import the actual mapping from the loaded
    # historical physical-code package.
    from src.physics.kh_supersonic_riccati_residual import y_to_xi

    direct = cfg.get("modal_representation") in (
        "p_grad", "p_scaled"
    )

    req(direct == (parent == "PINN_02"),
        "Unexpected modal representation")

    def predict(target):

        alpha = float(target["alpha"])
        mach = float(target["Mach"])

        t0 = time.perf_counter_ns()

        with torch.no_grad():

            a = torch.tensor([[alpha]], dtype=dtype)
            m = torch.tensor([[mach]], dtype=dtype)

            cr, ci = model.get_spectrum(a, m)

            cr = float(cr.item())
            ci = float(ci.item())

            t1 = time.perf_counter_ns()

            y = torch.as_tensor(
                GRID, dtype=dtype
            ).reshape(-1, 1)

            xi = y_to_xi(
                y, model.get_mapping_scale()
            )

            aa = torch.full_like(y, alpha)
            mm = torch.full_like(y, mach)

            raw = model(xi, aa, mm).cpu().numpy()

        if direct:

            req(raw.shape == (241, 4),
                "Unexpected direct output shape")

            pp = raw[:,0] + 1j*raw[:,1]

            # The network already returns physical dp/dy.
            dp = raw[:,2] + 1j*raw[:,3]

        else:

            req(raw.shape == (241, 3),
                "Unexpected Riccati output shape")

            k, q, logA = raw.T

            phase = np.zeros(241)

            phase[1:] = np.cumsum(
                .5*(q[1:]+q[:-1])*np.diff(GRID)
            )

            phase -= phase[120]

            pp = np.exp(
                np.clip(logA, -70, 70) + 1j*phase
            )

            dp = pp*(k + 1j*q)

        t2 = time.perf_counter_ns()

        return cr, ci, pp, dp, {
            "spectral_seconds": (t1-t0)*1e-9,
            "modal_seconds": (t2-t1)*1e-9,
            "total_seconds": (t2-t0)*1e-9
        }

    # Warm model, Torch kernels and modal postprocessing.
    for _ in range(5):
        predict(job["targets"][0])

    old = {
        r["target_id"]: r
        for r in readcsv(
            verify(plan["direct_sources"][atlas])
        )
    }

    refpath = verify(plan["reference"])

    refs = {
        r["target_id"]: r for r in readcsv(refpath)
    }

    # Measure all predictions before loading any
    # individual modal reference arrays.
    predictions = [
        predict(t) for t in job["targets"]
    ]

    result = []

    for target, prediction in zip(
        job["targets"], predictions
    ):

        cr, ci, pp, dp, times = prediction

        tid = target["target_id"]
        d = old[tid]
        ref = refs[tid]

        req(d["parent"] == parent,
            "Frozen route drift")

        req(
            d["checkpoint_sha256"] ==
            entry["checkpoint"]["sha256"],
            "Checkpoint identity mismatch"
        )

        req(
            np.isfinite(pp).all()
            and np.isfinite(dp).all()
            and math.isfinite(cr)
            and math.isfinite(ci),
            "Nonfinite direct prediction"
        )

        # Reproduction verification outside timing.
        er = abs(cr-float(d["cr_pred"]))
        ei = abs(ci-float(d["ci_pred"]))

        req(er <= 1e-6 and ei <= 1e-6,
            "Spectral reproduction drift")

        mode = refpath.parent / ref["mode_file"]

        req(sha(mode) == ref["mode_sha256"],
            "Reference mode drift")

        score = sm.score(pp, dp, mode)

        old_s8 = int(d["modal_pass"])

        modal_delta = max(
            abs(score[k]-float(d[k]))
            for k in (
                "p_rel_l2", "p_overlap", "dp_overlap"
            )
        )

        result.append({
            **target,
            **times,
            "atlas": atlas,
            "checkpoint_sha256":
                entry["checkpoint"]["sha256"],
            "cpu_model": cpu,
            "spectral_cr_difference": er,
            "spectral_ci_difference": ei,
            "modal_metric_max_difference": modal_delta,
            "frozen_s5_pass": int(d["s5_pass"]),
            "frozen_s8_pass": old_s8,
            "frozen_joint_pass": int(d["joint_pass"]),
            "reproduced_s8_pass": score["modal_pass"],
            "modal_status_agrees":
                int(old_s8 == score["modal_pass"])
        })

    folder = OUT / f"TASK_{index:03d}"

    req(not folder.exists(), "Task already exists")

    folder.mkdir()

    path = folder / "POINTWISE.csv"

    writecsv(path, result)

    save(folder / "COMPLETE.json", {
        "index": index,
        "atlas": atlas,
        "parent": parent,
        "n": len(result),
        "plan_sha256": sha(PLAN),
        "pointwise": pin(path)
    })

    print(
        "DIRECT_TIMING_TASK_PASS",
        index, atlas, parent,
        "N", len(result),
        "P50_MS",
        1000*np.median([
            r["total_seconds"] for r in result
        ]),
        "MODAL_AGREEMENTS",
        sum(r["modal_status_agrees"] for r in result),
        flush=True
    )

def report():

    plan = getplan()
    rows = []

    for job in plan["jobs"]:

        folder = OUT / f"TASK_{job['index']:03d}"

        cert = load(folder / "COMPLETE.json")

        req(cert["plan_sha256"] == sha(PLAN),
            "Worker plan drift")

        local = readcsv(verify(cert["pointwise"]))

        req(
            len(local) == cert["n"] == len(job["targets"]),
            "Incomplete timing task"
        )

        rows.extend(local)

    req(len(rows) == 6000, "Incomplete timing matrix")

    req(
        len({
            (r["atlas"], r["target_id"]) for r in rows
        }) == 6000,
        "Duplicate timing target"
    )

    def summarize(local):

        success = [
            r for r in local
            if int(r["frozen_joint_pass"])
        ]

        total = sum(
            float(r["total_seconds"]) for r in local
        )

        return {
            "n": len(local),
            "frozen_joint_pass": len(success),
            "modal_status_disagreements": sum(
                1-int(r["modal_status_agrees"])
                for r in local
            ),
            "max_modal_metric_difference": max(
                float(r["modal_metric_max_difference"])
                for r in local
            ),
            "all_attempts": {
                k: stats([float(r[k]) for r in local])
                for k in (
                    "spectral_seconds",
                    "modal_seconds",
                    "total_seconds"
                )
            },
            "joint_successful": {
                k: stats([float(r[k]) for r in success])
                for k in (
                    "spectral_seconds",
                    "modal_seconds",
                    "total_seconds"
                )
            },
            "compute_seconds_per_joint_success":
                total/len(success)
        }

    summary = {}

    for atlas in ATLAS:

        local = [
            r for r in rows if r["atlas"] == atlas
        ]

        req(len(local) == 2000, "Incomplete atlas")

        summary[atlas] = summarize(local)

        req(
            summary[atlas]["frozen_joint_pass"] ==
            EXPECTED[atlas][2],
            "Frozen scientific result drift"
        )

    summary["POOLED"] = summarize(rows)

    writecsv(OUT / "ALL_POINTWISE_6000.csv", rows)

    save(OUT / "REPORT.json", {
        "protocol": "DIRECT_PINN_WARM_CPU_241_GRID",
        "n": 6000,
        "summaries": summary,
        "cpu_models": dict(Counter(
            r["cpu_model"] for r in rows
        )),
        "pointwise": pin(OUT / "ALL_POINTWISE_6000.csv"),
        "routing_preassigned": True,
        "checkpoint_loading_timed": False,
        "reference_scoring_timed": False
    })

    for name, s in summary.items():

        print("\n==========", name, "==========")

        print("N", s["n"])
        print("JOINT", s["frozen_joint_pass"])
        print(
            "MODAL_DISAGREEMENTS",
            s["modal_status_disagreements"]
        )

        print(
            "MAX_MODAL_METRIC_DIFFERENCE",
            s["max_modal_metric_difference"]
        )

        for label in (
            "all_attempts", "joint_successful"
        ):

            for k, v in s[label].items():

                print(
                    label, k,
                    "MEAN_MS", 1000*v["mean"],
                    "P50_MS", 1000*v["median"],
                    "P95_MS", 1000*v["p95"]
                )

        print(
            "COST_PER_SUCCESS_MS",
            1000*s["compute_seconds_per_joint_success"]
        )

    print("DIRECT_TIMING_REPORT_PASS 6000/6000")

def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--stage",
        choices=("prepare", "worker", "report"),
        required=True
    )

    p.add_argument("--index", type=int)

    args = p.parse_args()

    if args.stage == "prepare":
        prepare()
    elif args.stage == "worker":
        worker(args.index)
    else:
        report()

if __name__ == "__main__":
    main()
