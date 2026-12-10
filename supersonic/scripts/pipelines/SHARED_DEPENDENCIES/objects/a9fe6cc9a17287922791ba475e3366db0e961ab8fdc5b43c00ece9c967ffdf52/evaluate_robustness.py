#!/usr/bin/env python3
import os
import sys
import csv
import json
import copy
import math
import argparse
import statistics
import subprocess
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from collections import Counter

WORK = Path(os.environ["WORK"])
ROBUST = Path(os.environ["KH_ROBUST"])
OUT = Path(os.environ["KH_ROBUST_EVAL"])

BASE = WORK / "KH_SUP_COMPOSITE17_FIX1_EVAL_V3_20261207"

def imported(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Import failed: " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

rb = imported(
    ROBUST / "robustness.py",
    "robustness_training_runtime"
)

req = rb.req
sha = rb.sha
pin = rb.pin
verify = rb.verify
load = rb.load
save = rb.save
readcsv = rb.readcsv
writecsv = rb.writecsv

# ----------------------------------------------------------
# Frozen training and evaluation inputs
# ----------------------------------------------------------

def inputs():

    plan = load(ROBUST / "PLAN.json")

    verify(plan["script"])
    verify(plan["baseline_plan"])
    verify(plan["targeted_plan"])
    verify(plan["reference_report"])

    req(plan["n_jobs"] == 34, "Expected 34 trainings")
    req(plan["seeds"] == [2345, 3456], "Seed drift")
    req(not plan["blocked_indices"], "Blocked trainings")
    req(len(plan["models"]) == 17, "Expected 17 experts")

    old = load(BASE / "PLAN.json")

    verify(old["script"])
    verify(old["fix1_csv"])
    verify(old["pointwise_route"])
    verify(old["checkpoint_manifest"])

    for item in old["code"].values():
        verify(item)

    for item in plan["launchers"].values():
        verify(item)

    for item in plan["direct_sources"].values():
        verify(item)

    ref = load(plan["reference_report"]["path"])

    verify(ref["pointwise"])

    req(
        (
            ref["n"],
            ref["spectral_pass"],
            ref["modal_pass"],
            ref["joint_pass"]
        ) == (2000, 1929, 1995, 1924),
        "Reference atlas drift"
    )

    return plan, old, ref

# ----------------------------------------------------------
# Verify the 34 actual trained checkpoints
# ----------------------------------------------------------

def prepare():

    req(
        not (OUT / "PLAN.json").exists(),
        "Evaluation already prepared"
    )

    plan, old, ref = inputs()

    jobid = (ROBUST / "JOBID.txt").read_text().strip()

    req(jobid == "1434576", "Unexpected training job")

    accounting = subprocess.check_output(
        [
            "sacct", "-X", "-n", "-P", "-j", jobid,
            "--format=JobID%40,State%30,ExitCode%20"
        ],
        text=True
    )

    states = {}

    for line in accounting.splitlines():
        fields = [x.strip() for x in line.split("|")]
        if len(fields) >= 3:
            states[fields[0]] = tuple(fields[1:3])

    for i in range(34):
        req(
            states.get(f"{jobid}_{i}")
            == ("COMPLETED", "0:0"),
            f"Training task not completed: {i}"
        )

    print("SLURM_TRAINING_PASS 34/34")

    tasks = []
    initial_hashes = {}

    for j in plan["jobs"]:

        m = j["model"]
        parent = j["parent"]
        seed = j["seed"]
        index = j["index"]

        req(j["ready"], "Training task was not ready")

        run = ROBUST / "runs" / f"SEED_{seed}" / parent

        certpath = run / "COMPLETE_ROBUSTNESS.json"

        cert = load(certpath)

        req(cert["index"] == index, "Index mismatch")
        req(cert["parent"] == parent, "Parent mismatch")
        req(cert["candidate"] == m["candidate"],
            "Candidate mismatch")
        req(cert["seed"] == seed, "Seed mismatch")
        req(cert["phase"] == "full", "Not full training")
        req(cert["steps"] == m["steps"], "Step mismatch")

        req(
            cert["learning_rates"] == m["learning_rates"],
            "LR mismatch"
        )

        req(
            cert["n_anchors"] == m["anchors"]["n"],
            "Anchor count mismatch"
        )

        req(
            cert["plan_sha256"] == sha(ROBUST / "PLAN.json"),
            "Training plan SHA mismatch"
        )

        req(cert["test_audited"] is False,
            "Historical test split exposed")

        req(
            cert["selection_policy"] == m["selection"],
            "Checkpoint selection mismatch"
        )

        for label in (
            "trainer", "config", "history",
            "initial_checkpoint", "best_checkpoint",
            "final_checkpoint", "selected_checkpoint"
        ):
            verify(cert[label])

        req(
            cert["trainer"]["sha256"] == m["trainer"]["sha256"],
            "Trainer SHA mismatch"
        )

        selected = verify(cert["selected_checkpoint"])

        req(
            selected.resolve()
            == (run / m["selection"]).resolve(),
            "Wrong selected checkpoint"
        )

        if parent == "PINN_16":
            req(
                selected.name == "final_checkpoint.pt",
                "PINN_16 policy drift"
            )
        else:
            req(
                selected.name == "best_joint_checkpoint.pt",
                "Best joint policy drift"
            )

        cfg = load(cert["config"]["path"])

        expected = load(verify(m["config"]))
        expected["seed"] = seed
        expected["output_dir"] = str(run)

        req(cfg == expected, "Scientific configuration drift")

        req(
            load(run / "resolved_config.json") == cfg,
            "Resolved configuration mismatch"
        )

        anchors = m["anchors"]

        verify(anchors["dataset"])
        verify(anchors["modal_index"])

        for a in anchors["anchors"]:
            verify(a["mode"])

        initial_hashes.setdefault(parent, []).append(
            cert["initial_checkpoint"]["sha256"]
        )

        tasks.append({
            "index": index,
            "seed": seed,
            "parent": parent,
            "candidate": m["candidate"],
            "parent_index": old["parents"].index(parent),
            "n": old["count_per_parent"][parent],
            "config": cert["config"],
            "checkpoint": cert["selected_checkpoint"],
            "certificate": pin(certpath),
            "trainer": cert["trainer"]
        })

        print(
            "CHECKPOINT_PASS",
            seed, parent, m["candidate"],
            "N_TARGETS", old["count_per_parent"][parent],
            "STEPS", sum(m["steps"]),
            "SELECTION", selected.name
        )

    req(len(tasks) == 34, "Incomplete evaluation matrix")

    req(
        sum(t["n"] for t in tasks) == 4000,
        "Expected 4000 evaluations"
    )

    for parent, hashes in initial_hashes.items():
        req(
            len(hashes) == 2 and hashes[0] != hashes[1],
            "Identical initial checkpoint files " + parent
        )

    for seed in plan["seeds"]:

        local = [t for t in tasks if t["seed"] == seed]

        req(len(local) == 17, "Incomplete seed atlas")
        req(sum(t["n"] for t in local) == 2000,
            "Incomplete seed coverage")

        folder = OUT / f"SEED_{seed}"
        folder.mkdir(exist_ok=False)
        (folder / "workers").mkdir()

    evaluation = {
        "protocol": "KH_SUP_ATLAS17_ROBUSTNESS_FIX1_V1",
        "script": pin(Path(__file__)),
        "training_plan": pin(ROBUST / "PLAN.json"),
        "canonical_evaluator": old["script"],
        "baseline_plan": pin(BASE / "PLAN.json"),
        "reference_report": plan["reference_report"],
        "reference_pointwise": ref["pointwise"],
        "tasks": tasks,
        "seeds": plan["seeds"],
        "n_models": 34,
        "n_evaluations": 4000,
        "router_unchanged": True,
        "criteria_unchanged": True,
        "no_checkpoint_reselection": True
    }

    save(OUT / "PLAN.json", evaluation)

    print("TRAINING_CERTIFICATES_PASS 34/34")
    print("INITIAL_CHECKPOINT_FILE_DIGESTS_DISTINCT 17/17")
    print("REFERENCE_ATLAS_UNCHANGED")
    print("ROBUSTNESS_EVAL_PREPARE_PASS 34 4000")

def get_eval_plan():

    p = load(OUT / "PLAN.json")

    for label in (
        "script", "training_plan",
        "canonical_evaluator", "baseline_plan",
        "reference_report", "reference_pointwise"
    ):
        verify(p[label])

    req(p["n_models"] == 34, "Model count drift")
    req(p["n_evaluations"] == 4000, "Count drift")

    return p

# ----------------------------------------------------------
# Reuse the canonical V3 scoring worker
# ----------------------------------------------------------

def worker(index):

    import torch

    p = get_eval_plan()
    plan, old, ref = inputs()

    task = p["tasks"][index]
    j = plan["jobs"][index]
    m = j["model"]

    req(task["index"] == index, "Evaluation index drift")
    req(task["seed"] == j["seed"], "Seed drift")
    req(task["parent"] == j["parent"], "Parent drift")

    parent = task["parent"]
    seed = task["seed"]

    cert = load(verify(task["certificate"]))
    cfg = load(verify(task["config"]))
    ckpath = verify(task["checkpoint"])

    req(cert["seed"] == seed, "Certificate seed drift")

    req(
        cert["selected_checkpoint"] == task["checkpoint"],
        "Selected checkpoint drift"
    )

    ev = imported(
        verify(p["canonical_evaluator"]),
        "canonical_fix1_evaluator"
    )

    canonical = ev.getplan(BASE)

    # Recover the scorer and coordinate mapping from
    # the original expert. Its modal representation
    # is unchanged, including the targeted P04 variant.
    old_model, scorer, mapping, loader = ev.build_model(
        parent, canonical
    )

    del old_model

    trainer = rb.runtime(m, plan)

    req(
        Path(trainer.__file__).resolve()
        == verify(task["trainer"]).resolve(),
        "Runtime trainer mismatch"
    )

    checkpoint = torch.load(
        ckpath, map_location="cpu", weights_only=False
    )

    req(
        checkpoint["config"] == cfg,
        "Checkpoint configuration drift"
    )

    if m["selection"] == "best_joint_checkpoint.pt":
        req(checkpoint["stage"] == "joint",
            "Selected checkpoint is not joint")

    model = trainer.build_model(cfg)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.cpu().eval()

    req(
        all(bool(torch.isfinite(q).all())
            for q in model.parameters()),
        "Nonfinite model parameters"
    )

    print(
        "ROBUSTNESS_MODEL_LOAD_PASS",
        seed, parent,
        "SCORER", scorer.__name__,
        flush=True
    )

    # Local substitution of model weights only.
    localplan = copy.deepcopy(canonical)

    selected = localplan["models"][parent]

    selected["candidate"] = task["candidate"]
    selected["path"] = str(ckpath)
    selected["sha256"] = task["checkpoint"]["sha256"]

    req(selected["n"] == task["n"], "Routing count drift")

    seedout = OUT / f"SEED_{seed}"

    def local_getplan(path):
        req(
            Path(path).resolve() == seedout.resolve(),
            "Unexpected evaluation output"
        )
        return localplan

    def local_builder(requested_parent, unused_plan):
        req(requested_parent == parent,
            "Unexpected requested expert")
        return (
            model, scorer, mapping,
            "ROBUSTNESS_STRICT_" + loader
        )

    ev.getplan = local_getplan
    ev.build_model = local_builder

    ev.worker(
        SimpleNamespace(
            out=seedout,
            index=task["parent_index"]
        )
    )

    path = seedout / "workers" / f"{parent}.csv"
    meta = load(seedout / "workers" / f"{parent}.json")

    req(meta["pointwise_sha256"] == sha(path),
        "Output SHA mismatch")

    req(meta["checkpoint_sha256"] ==
        task["checkpoint"]["sha256"],
        "Output checkpoint mismatch")

    req(meta["modal_unassessed"] == 0,
        "Technical modal error")

    req(meta["n"] == task["n"], "Incomplete worker")

    print(
        "ROBUSTNESS_EVAL_PASS",
        seed, parent,
        "N", meta["n"],
        "S5", meta["s5_pass"],
        "JOINT", meta["joint_pass"],
        flush=True
    )

# ----------------------------------------------------------
# Detailed diagnostics and statistics
# ----------------------------------------------------------

def percentile(values, p):

    x = sorted(values)

    i = p * (len(x) - 1)
    lo = int(math.floor(i))
    hi = int(math.ceil(i))

    return x[lo] + (i-lo)*(x[hi]-x[lo])

def stats(values):

    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "p05": percentile(values, .05),
        "p95": percentile(values, .95),
        "min": min(values),
        "max": max(values)
    }

METRICS = (
    "cr_abs_error",
    "ci_abs_error",
    "cr_relative_error",
    "ci_relative_error",
    "omega_i_abs_error",
    "p_rel_l2",
    "p_overlap",
    "dp_overlap"
)

def diagnostics(r):

    flags = {
        "CR_ABS": float(r["cr_abs_error"]) > .01,
        "CR_REG": float(r["cr_relative_error"]) > .10,
        "CI_ABS": float(r["ci_abs_error"]) > .01,
        "CI_REG": float(r["ci_relative_error"]) > .10,
        "OMEGA": float(r["omega_i_abs_error"]) > .002,
        "P_L2": float(r["p_rel_l2"]) > .35,
        "P_OVERLAP": float(r["p_overlap"]) < .90,
        "DP_OVERLAP": float(r["dp_overlap"]) < .80,
        "MASK": float(r["mask_n"]) < 32
    }

    crfail = flags["CR_ABS"] or flags["CR_REG"]

    cifail = (
        flags["CI_ABS"]
        or flags["CI_REG"]
        or flags["OMEGA"]
    )

    if crfail and cifail:
        component = "CR_AND_CI"
    elif crfail:
        component = "CR_ONLY"
    elif cifail:
        component = "CI_ONLY"
    else:
        component = "NONE"

    return flags, component

def regime(x):

    x = abs(float(x))

    if x <= .05:
        return "FLOOR_LE_0P05"
    if x < .10:
        return "RELATIVE_0P05_TO_0P10"
    return "GE_0P10"

def summarize(rows):

    counts = Counter()
    categories = Counter()
    components = Counter()
    violations = Counter()
    cr_regimes = Counter()
    ci_regimes = Counter()
    patterns = Counter()

    for r in rows:

        tid = r["target_id"]

        req(r["modal_status"] == "EVALUATED",
            "Unassessed mode " + tid)

        for key in METRICS + (
            "cr_pred", "ci_pred", "mask_n"
        ):
            req(math.isfinite(float(r[key])),
                "Nonfinite metric " + tid + " " + key)

        cr = float(r["cr_ref"])
        ci = float(r["ci_ref"])

        ecr = abs(float(r["cr_pred"]) - cr)
        eci = abs(float(r["ci_pred"]) - ci)

        calculated = {
            "cr_abs_error": ecr,
            "ci_abs_error": eci,
            "cr_relative_error": ecr / max(abs(cr), .05),
            "ci_relative_error": eci / max(abs(ci), .05),
            "omega_i_abs_error": float(r["alpha"]) * eci
        }

        for key, value in calculated.items():
            req(
                math.isclose(
                    float(r[key]), value,
                    rel_tol=1e-10,
                    abs_tol=1e-12
                ),
                "Spectral metric mismatch " + tid
            )

        s5 = int(r["s5_pass"])
        s8 = int(r["modal_pass"])
        joint = int(r["joint_pass"])

        req(all(v in (0,1) for v in (s5,s8,joint)),
            "Invalid pass flag")

        flags, component = diagnostics(r)

        spectral_keys = (
            "CR_ABS", "CR_REG",
            "CI_ABS", "CI_REG", "OMEGA"
        )

        modal_keys = (
            "P_L2", "P_OVERLAP",
            "DP_OVERLAP", "MASK"
        )

        req(
            s5 == int(not any(flags[k] for k in spectral_keys)),
            "S5 criterion mismatch " + tid
        )

        req(
            s8 == int(not any(flags[k] for k in modal_keys)),
            "S8 criterion mismatch " + tid
        )

        req(joint == int(bool(s5 and s8)),
            "Joint flag mismatch")

        if joint:
            cat = "JOINT_PASS"
        elif s5:
            cat = "MODAL_ONLY_FAIL"
        elif s8:
            cat = "SPECTRAL_ONLY_FAIL"
        else:
            cat = "BOTH_FAIL"

        req(cat == r["joint_category"], "Category drift")

        counts["n"] += 1
        counts["s5"] += s5
        counts["s8"] += s8
        counts["joint"] += joint

        categories[cat] += 1

        violations.update(
            k for k, v in flags.items() if v
        )

        if not s5:

            components[component] += 1

            patterns[
                "+".join(k for k in spectral_keys if flags[k])
            ] += 1

            if component in ("CR_ONLY", "CR_AND_CI"):
                cr_regimes[regime(cr)] += 1

            if component in ("CI_ONLY", "CR_AND_CI"):
                ci_regimes[regime(ci)] += 1

    n = counts["n"]

    return {
        "n": n,
        "s5": counts["s5"],
        "s8": counts["s8"],
        "joint": counts["joint"],
        "s5_pct": 100 * counts["s5"]/n,
        "s8_pct": 100 * counts["s8"]/n,
        "joint_pct": 100 * counts["joint"]/n,
        "joint_categories": dict(categories),
        "spectral_failure_components": dict(components),
        "spectral_failure_patterns": dict(patterns),
        "criterion_violations": dict(violations),
        "cr_failure_regimes": dict(cr_regimes),
        "ci_failure_regimes": dict(ci_regimes),
        "metrics": {
            k: stats([float(r[k]) for r in rows])
            for k in METRICS
        }
    }

# ----------------------------------------------------------
# Consolidation of both atlases
# ----------------------------------------------------------

def report():

    p = get_eval_plan()
    plan, old, ref = inputs()

    baseline = readcsv(verify(p["reference_pointwise"]))

    refrows = {r["target_id"]: r for r in baseline}

    req(len(baseline) == len(refrows) == 2000,
        "Reference atlas count mismatch")

    parents = old["parents"]

    allrows = {"REFERENCE": refrows}
    summaries = {
        "REFERENCE": {
            "global": summarize(baseline),
            "per_parent": {
                parent: summarize([
                    r for r in baseline if r["parent"] == parent
                ])
                for parent in parents
            }
        }
    }

    outputs = {}
    pending_outputs = []

    for seed in p["seeds"]:

        label = f"SEED_{seed}"
        root = OUT / label
        rows = []

        for task in p["tasks"]:

            if task["seed"] != seed:
                continue

            parent = task["parent"]

            path = root / "workers" / f"{parent}.csv"
            meta = load(root / "workers" / f"{parent}.json")

            req(meta["pointwise_sha256"] == sha(path),
                "Worker SHA mismatch")

            req(meta["modal_unassessed"] == 0,
                "Unassessed mode")

            req(
                meta["checkpoint_sha256"] ==
                task["checkpoint"]["sha256"],
                "Checkpoint provenance mismatch"
            )

            local = readcsv(path)

            req(len(local) == task["n"] == meta["n"],
                "Local count mismatch")

            local_summary = summarize(local)

            req(
                local_summary["s5"] == meta["s5_pass"]
                and local_summary["joint"] == meta["joint_pass"],
                "Worker summary mismatch"
            )

            expected_ids = {
                tid for tid, r in refrows.items()
                if r["parent"] == parent
            }

            req(
                {r["target_id"] for r in local} == expected_ids,
                "Expert routing drift"
            )

            for r in local:

                b = refrows[r["target_id"]]

                req(r["parent"] == parent, "Parent drift")

                req(
                    r["selected_checkpoint_name"] ==
                    task["candidate"],
                    "Candidate drift"
                )

                req(
                    r["checkpoint_sha256"] ==
                    task["checkpoint"]["sha256"],
                    "Row checkpoint drift"
                )

                req(
                    r["mode_sha256"] == b["mode_sha256"],
                    "Mode reference drift"
                )

                for key in (
                    "Mach", "alpha", "cr_ref", "ci_ref"
                ):
                    req(
                        float(r[key]) == float(b[key]),
                        "Reference coordinate or value drift"
                    )

            rows.extend(local)

        data = {r["target_id"]: r for r in rows}

        req(len(rows) == len(data) == 2000,
            "Incomplete atlas")

        req(set(data) == set(refrows), "Target ID drift")

        rows.sort(key=lambda r: int(r["target_id"]))

        allrows[label] = data

        global_summary = summarize(rows)

        local_summaries = {
            parent: summarize([
                r for r in rows if r["parent"] == parent
            ])
            for parent in parents
        }

        summaries[label] = {
            "global": global_summary,
            "per_parent": local_summaries
        }

        pending_outputs.append((
            root / "POINTWISE_FIX1_2000.csv", rows
        ))

        pending_outputs.append((
            root / "JOINT_FAILURES.csv",
            [r for r in rows if int(r["joint_pass"]) == 0]
        ))

    # Compare identical targets across the two new seeds.
    a = allrows["SEED_2345"]
    b = allrows["SEED_3456"]

    transitions = []
    joint_patterns = Counter()
    spectral_patterns = Counter()
    modal_patterns = Counter()

    delta_cr = []
    delta_ci = []

    comparison = {}

    for label in ("SEED_2345", "SEED_3456"):

        changes = Counter()

        for tid, r in allrows[label].items():

            was = int(refrows[tid]["joint_pass"])
            now = int(r["joint_pass"])

            if was and now:
                changes["STABLE_PASS"] += 1
            elif not was and now:
                changes["RECOVERED"] += 1
            elif was and not now:
                changes["REGRESSION"] += 1
            else:
                changes["STABLE_FAIL"] += 1

        comparison[label] = dict(changes)

    for tid in sorted(refrows, key=int):

        original = refrows[tid]
        ra = a[tid]
        rbrow = b[tid]

        ja = int(ra["joint_pass"])
        jb = int(rbrow["joint_pass"])

        jp = f"{ja}{jb}"

        sp = ra["s5_pass"] + rbrow["s5_pass"]
        mp = ra["modal_pass"] + rbrow["modal_pass"]

        joint_patterns[jp] += 1
        spectral_patterns[sp] += 1
        modal_patterns[mp] += 1

        dr = abs(float(ra["cr_pred"]) -
                 float(rbrow["cr_pred"]))

        di = abs(float(ra["ci_pred"]) -
                 float(rbrow["ci_pred"]))

        delta_cr.append(dr)
        delta_ci.append(di)

        flags_a, comp_a = diagnostics(ra)
        flags_b, comp_b = diagnostics(rbrow)

        transitions.append({
            "target_id": tid,
            "parent": original["parent"],
            "Mach": original["Mach"],
            "alpha": original["alpha"],
            "cr_ref": original["cr_ref"],
            "ci_ref": original["ci_ref"],
            "reference_s5": original["s5_pass"],
            "reference_s8": original["modal_pass"],
            "reference_joint": original["joint_pass"],
            "seed2345_s5": ra["s5_pass"],
            "seed2345_s8": ra["modal_pass"],
            "seed2345_joint": ja,
            "seed3456_s5": rbrow["s5_pass"],
            "seed3456_s8": rbrow["modal_pass"],
            "seed3456_joint": jb,
            "seed2345_category": ra["joint_category"],
            "seed3456_category": rbrow["joint_category"],
            "seed2345_failure_component": comp_a,
            "seed3456_failure_component": comp_b,
            "seed2345_violations": "+".join(
                k for k,v in flags_a.items() if v
            ) or "NONE",
            "seed3456_violations": "+".join(
                k for k,v in flags_b.items() if v
            ) or "NONE",
            "seed2345_cr_pred": ra["cr_pred"],
            "seed3456_cr_pred": rbrow["cr_pred"],
            "seed2345_ci_pred": ra["ci_pred"],
            "seed3456_ci_pred": rbrow["ci_pred"],
            "seed2345_dp_overlap": ra["dp_overlap"],
            "seed3456_dp_overlap": rbrow["dp_overlap"],
            "abs_delta_cr_between_seeds": dr,
            "abs_delta_ci_between_seeds": di,
            "joint_seed_pattern": jp
        })

    pending_outputs.append((
        OUT / "POINTWISE_SEED_COMPARISON_2000.csv",
        transitions
    ))

    pending_outputs.append((
        OUT / "COMMON_JOINT_FAILURES.csv",
        [r for r in transitions
         if r["joint_seed_pattern"] == "00"]
    ))

    pending_outputs.append((
        OUT / "SEED_DEPENDENT_JOINT_FAILURES.csv",
        [r for r in transitions
         if r["joint_seed_pattern"] in ("01", "10")]
    ))

    seed_stats = {}

    for key in ("s5_pct", "s8_pct", "joint_pct"):

        values = [
            summaries[f"SEED_{seed}"]["global"][key]
            for seed in p["seeds"]
        ]

        seed_stats[key] = {
            "values": values,
            "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values),
            "min": min(values),
            "max": max(values)
        }

    result = {
        "protocol": p["protocol"],
        "evaluation_plan": pin(OUT / "PLAN.json"),
        "n_new_evaluations": 4000,
        "summaries": summaries,
        "new_seed_statistics": seed_stats,
        "comparison_to_reference": comparison,
        "joint_seed_patterns": dict(joint_patterns),
        "spectral_seed_patterns": dict(spectral_patterns),
        "modal_seed_patterns": dict(modal_patterns),
        "spectral_prediction_dispersion": {
            "abs_delta_cr": stats(delta_cr),
            "abs_delta_ci": stats(delta_ci)
        },
        "scientific_scope": (
            "FIXED_PROTOCOL_RETRAINING_ON_DEVELOPMENT_BENCHMARK"
        ),
        "reference_atlas_posthoc_selected": True,
        "standard_schedule_override": [
            "PINN_02", "PINN_16"
        ],
        "no_checkpoint_reselection": True
    }

    # Refuse overwrites before producing consolidated outputs.
    for path, data in pending_outputs:
        req(not path.exists(), "Output exists " + str(path))

    req(not (OUT / "ROBUSTNESS_REPORT.json").exists(),
        "Report already exists")

    for path, data in pending_outputs:

        if data:
            writecsv(path, data)
        else:
            fields = (
                list(transitions[0])
                if path.parent == OUT
                else list(baseline[0])
            )
            with path.open("x", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()

        outputs[str(path.relative_to(OUT))] = pin(path)

    result["outputs"] = outputs

    save(OUT / "ROBUSTNESS_REPORT.json", result)

    print("\n========== GLOBAL RESULTS ==========")

    for label, item in summaries.items():

        g = item["global"]

        print(
            label,
            "N", g["n"],
            "S5", g["s5"],
            "S8", g["s8"],
            "JOINT", g["joint"],
            "JOINT_PCT", f"{g['joint_pct']:.2f}"
        )

        print("CATEGORIES", g["joint_categories"])
        print("SPECTRAL_COMPONENTS",
              g["spectral_failure_components"])
        print("VIOLATIONS", g["criterion_violations"])
        print("CR_FAILURE_REGIMES", g["cr_failure_regimes"])
        print("CI_FAILURE_REGIMES", g["ci_failure_regimes"])

    print("\n========== PER-PINN RESULTS ==========")

    for parent in parents:

        print(parent)

        for label, item in summaries.items():

            g = item["per_parent"][parent]

            print(
                " ", label,
                "N", g["n"],
                "S5", g["s5"],
                "S8", g["s8"],
                "JOINT", g["joint"]
            )

    print("\n========== GLOBAL METRICS ==========")

    for label, item in summaries.items():

        print(label)

        for key, values in item["global"]["metrics"].items():

            print(
                key,
                "MEDIAN", f"{values['median']:.8e}",
                "P05", f"{values['p05']:.8e}",
                "P95", f"{values['p95']:.8e}",
                "MIN", f"{values['min']:.8e}",
                "MAX", f"{values['max']:.8e}"
            )

    print("\n========== NEW SEED ROBUSTNESS ==========")

    print(json.dumps(seed_stats, indent=2))

    print("\n========== FAILURE PERSISTENCE ==========")

    print("JOINT_PATTERNS", dict(joint_patterns))
    print("SPECTRAL_PATTERNS", dict(spectral_patterns))
    print("MODAL_PATTERNS", dict(modal_patterns))

    print(
        "COMMON_JOINT_FAILURES",
        joint_patterns["00"]
    )

    print(
        "SEED_DEPENDENT_JOINT_FAILURES",
        joint_patterns["01"] + joint_patterns["10"]
    )

    print("\n========== CHANGES VS REFERENCE ==========")

    print(json.dumps(comparison, indent=2))

    print("\n========== PREDICTION DISPERSION ==========")

    print(json.dumps(
        result["spectral_prediction_dispersion"],
        indent=2
    ))

    print("\nREPORT", OUT / "ROBUSTNESS_REPORT.json")
    print("REPORT_SHA256", sha(OUT / "ROBUSTNESS_REPORT.json"))

    print("ROBUSTNESS_FINAL_REPORT_PASS 4000/4000")

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=("prepare", "worker", "report"),
        required=True
    )

    parser.add_argument("--index", type=int)

    args = parser.parse_args()

    if args.stage == "prepare":
        prepare()

    elif args.stage == "worker":

        req(
            args.index is not None
            and 0 <= args.index < 34,
            "Invalid task index"
        )

        worker(args.index)

    else:
        report()

if __name__ == "__main__":
    main()

