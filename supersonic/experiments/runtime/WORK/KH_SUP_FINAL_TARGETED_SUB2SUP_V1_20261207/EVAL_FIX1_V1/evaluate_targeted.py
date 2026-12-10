#!/usr/bin/env python3
import os
import sys
import json
import csv
import copy
import math
import hashlib
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from collections import Counter

WORK = Path(os.environ["WORK"])

TARGETED = Path(os.environ["KH_TARGETED"])
OUT = Path(os.environ["KH_TARGETED_EVAL"])

BASE = WORK / "KH_SUP_COMPOSITE17_FIX1_EVAL_V3_20261207"

EXPECTED = [
    ("P01_SPEC", "PINN_01", 38),
    ("P01_SPEC_PSCALED", "PINN_01", 38),
    ("P02_SPEC", "PINN_02", 32),
    ("P04_SPEC", "PINN_04", 27)
]

def req(ok, msg):
    if not ok:
        raise RuntimeError("STOP: " + msg)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def verify(item):
    path = Path(item["path"])
    req(path.is_file(), f"Missing file {path}")
    req(sha(path) == item["sha256"],
        f"SHA drift {path}")
    return path

def pin(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}

def save(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")

def readcsv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def imported(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    req(spec is not None and spec.loader is not None,
        f"Import failed {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def check_baseline():

    req(
        sha(BASE / "REPORT.json") ==
        "0d07b0fcf304a59d668adca972e155800fa607ef4eab693e4fbbb8b9d293b3e7",
        "Historical report changed"
    )

    req(
        sha(BASE / "POINTWISE_FIX1_2000.csv") ==
        "0b962993edf74c8f13fc652697fb14771dad75ad0c914860347970407091c446",
        "Historical predictions changed"
    )

    plan = load(BASE / "PLAN.json")

    verify(plan["script"])

    return plan

def prepare():

    req(not (OUT / "PLAN.json").exists(),
        "Evaluation already prepared")

    old = check_baseline()
    trainplan = load(TARGETED / "PLAN.json")

    verify(trainplan["script"])

    tasks = []

    for i, (name, parent, n) in enumerate(EXPECTED):

        task = trainplan["tasks"][i]

        req(task["name"] == name, "Task name drift")
        req(task["parent"] == parent, "Parent drift")

        req(old["count_per_parent"][parent] == n,
            "Reference count drift")

        run = TARGETED / "runs" / name
        certpath = run / "COMPLETE_TARGETED.json"

        cert = load(certpath)

        req(cert["name"] == name, "Certificate name mismatch")
        req(cert["parent"] == parent, "Certificate parent mismatch")
        req(cert["phase"] == "full", "Not a full training")

        req(cert["steps"] == [6000, 4000, 4000],
            "Training budget mismatch")

        req(cert["fresh_initialization"] is True,
            "Initialization not certified")

        req(cert["test_audited"] is False,
            "Historical test split exposed")

        req(
            cert["plan_sha256"] == sha(TARGETED / "PLAN.json"),
            "Training plan SHA mismatch"
        )

        best = verify(cert["best_checkpoint"])
        cfgpath = verify(cert["config"])

        verify(cert["initial_checkpoint"])
        verify(cert["final_checkpoint"])
        verify(cert["trainer"])

        req(
            best.resolve() ==
            (run / "best_joint_checkpoint.pt").resolve(),
            "Wrong selected checkpoint"
        )

        cfg = load(cfgpath)

        expected_cfg = copy.deepcopy(task["config"])
        expected_cfg["output_dir"] = str(run)

        req(cfg == expected_cfg,
            "Training configuration mismatch")

        req(load(run / "resolved_config.json") == cfg,
            "Resolved configuration mismatch")

        variant_out = OUT / name

        variant_out.mkdir(exist_ok=False)
        (variant_out / "workers").mkdir()

        tasks.append({
            "name": name,
            "parent": parent,
            "index": old["parents"].index(parent),
            "n": n,
            "checkpoint": pin(best),
            "config": pin(cfgpath),
            "certificate": pin(certpath),
            "representation": task["representation"]
        })

        print(
            "PREPARED", name,
            "PARENT", parent,
            "N", n,
            "CHECKPOINT_SHA", sha(best)
        )

    save(
        OUT / "PLAN.json",
        {
            "protocol": "TARGETED_FIX1_COMPARISON_V1",
            "script": pin(Path(__file__)),
            "training_plan": pin(TARGETED / "PLAN.json"),
            "baseline_plan": pin(BASE / "PLAN.json"),
            "baseline_pointwise": pin(
                BASE / "POINTWISE_FIX1_2000.csv"
            ),
            "tasks": tasks,
            "n_evaluations": 135,
            "routing_unchanged": True,
            "criteria_unchanged": True,
            "scientific_scope": "POSTHOC_DEVELOPMENT_ONLY"
        }
    )

    print("TARGETED_EVAL_PREPARE_PASS 4/4 135")

def worker(index):

    import torch

    comparison = load(OUT / "PLAN.json")

    verify(comparison["script"])
    verify(comparison["training_plan"])
    verify(comparison["baseline_plan"])
    verify(comparison["baseline_pointwise"])

    oldplan = check_baseline()

    trainplan = load(TARGETED / "PLAN.json")

    task = comparison["tasks"][index]
    traintask = trainplan["tasks"][index]

    name = task["name"]
    parent = task["parent"]

    req(traintask["name"] == name, "Task identity drift")

    cert = load(verify(task["certificate"]))
    cfg = load(verify(task["config"]))
    ckpath = verify(task["checkpoint"])

    for item in trainplan["launchers"].values():
        verify(item)

    for item in trainplan["direct_sources"].values():
        verify(item)

    verify(cert["trainer"])

    ev = imported(
        verify(oldplan["script"]),
        "canonical_fix1_evaluator"
    )

    # Real canonical input validation, before any substitution.
    oldplan = ev.getplan(BASE)

    original_builder = ev.build_model

    campaign = imported(
        verify(trainplan["script"]),
        "targeted_training_campaign"
    )

    # Recover the scorer and coordinate mapping from the
    # already validated historical representation.
    scorer_parent = (
        "PINN_02"
        if task["representation"] == "direct"
        else parent
    )

    old_model, scorer, mapping, loader = original_builder(
        scorer_parent, oldplan
    )

    del old_model

    trainer = campaign.runtime(traintask, trainplan)

    req(
        Path(trainer.__file__).resolve()
        == verify(cert["trainer"]).resolve(),
        "Runtime trainer mismatch"
    )

    model = trainer.build_model(cfg)

    checkpoint = torch.load(
        ckpath, map_location="cpu", weights_only=False
    )

    req(checkpoint["stage"] == "joint",
        "Invalid checkpoint stage")

    req(checkpoint["config"] == cfg,
        "Checkpoint configuration drift")

    model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )

    model.cpu().eval()

    req(
        all(bool(torch.isfinite(p).all())
            for p in model.parameters()),
        "Nonfinite model parameters"
    )

    print(
        "MODEL_LOAD_PASS", name,
        "SCORER_PARENT", scorer_parent,
        "SCORER", scorer.__name__,
        flush=True
    )

    # Substitute only the selected checkpoint in a local
    # in-memory copy of the validated V3 plan.
    localplan = copy.deepcopy(oldplan)

    selection = localplan["models"][parent]

    selection["candidate"] = name
    selection["path"] = str(ckpath)
    selection["sha256"] = task["checkpoint"]["sha256"]

    req(selection["n"] == task["n"],
        "Selected model routing count mismatch")

    variant_out = OUT / name

    def local_getplan(path):
        req(
            Path(path).resolve() == variant_out.resolve(),
            "Unexpected comparison output directory"
        )
        return localplan

    def local_builder(requested_parent, plan):
        req(requested_parent == parent,
            "Unexpected requested model")

        return (
            model,
            scorer,
            mapping,
            "TARGETED_STRICT_LOAD_" + loader
        )

    ev.getplan = local_getplan
    ev.build_model = local_builder

    # Execute the unmodified V3 scoring and CSV-writing logic.
    ev.worker(
        SimpleNamespace(
            out=variant_out,
            index=task["index"]
        )
    )

    meta = load(
        variant_out / "workers" / f"{parent}.json"
    )

    rows_path = (
        variant_out / "workers" / f"{parent}.csv"
    )

    req(meta["pointwise_sha256"] == sha(rows_path),
        "Output SHA mismatch")

    req(meta["modal_unassessed"] == 0,
        "Technical modal error")

    req(meta["n"] == task["n"],
        "Incomplete comparison evaluation")

    req(
        meta["checkpoint_sha256"] ==
        task["checkpoint"]["sha256"],
        "Output checkpoint mismatch"
    )

    print(
        "TARGETED_EVAL_PASS", name,
        "N", task["n"],
        "JOINT", meta["joint_pass"],
        flush=True
    )

def report():

    comparison = load(OUT / "PLAN.json")

    for label in (
        "script", "training_plan",
        "baseline_plan", "baseline_pointwise"
    ):
        verify(comparison[label])

    check_baseline()

    original = readcsv(BASE / "POINTWISE_FIX1_2000.csv")

    req(len(original) == 2000, "Historical count drift")

    summaries = []
    transitions = []

    print("\n========== TARGETED COMPARISON ==========")

    for task in comparison["tasks"]:

        name = task["name"]
        parent = task["parent"]

        run = OUT / name / "workers"

        path = run / f"{parent}.csv"
        meta = load(run / f"{parent}.json")

        req(sha(path) == meta["pointwise_sha256"],
            "Worker CSV SHA mismatch")

        req(meta["modal_unassessed"] == 0,
            "Unassessed modal output")

        new_rows = readcsv(path)

        old = {
            r["target_id"]: r for r in original
            if r["parent"] == parent
        }

        new = {r["target_id"]: r for r in new_rows}

        req(
            len(new_rows) == len(new) ==
            len(old) == task["n"],
            "Target count mismatch"
        )

        req(set(old) == set(new),
            "Target identity drift")

        categories = Counter()
        changes = Counter()
        components = Counter()
        violations = Counter()

        old_s5 = old_s8 = old_joint = 0
        new_s5 = new_s8 = new_joint = 0

        for tid, r in new.items():

            b = old[tid]

            req(r["parent"] == parent, "Parent drift")

            req(
                r["selected_checkpoint_name"] == name,
                "Variant identity drift"
            )

            req(
                r["checkpoint_sha256"] ==
                task["checkpoint"]["sha256"],
                "Checkpoint provenance drift"
            )

            req(r["mode_sha256"] == b["mode_sha256"],
                "Modal reference drift")

            for key in ("Mach", "alpha", "cr_ref", "ci_ref"):
                req(
                    float(r[key]) == float(b[key]),
                    f"Reference drift {tid} {key}"
                )

            req(r["modal_status"] == "EVALUATED",
                "Unassessed modal prediction")

            for key in (
                "cr_pred", "ci_pred",
                "cr_abs_error", "ci_abs_error",
                "cr_relative_error", "ci_relative_error",
                "omega_i_abs_error",
                "p_rel_l2", "p_overlap",
                "dp_overlap", "mask_n"
            ):
                req(math.isfinite(float(r[key])),
                    f"Nonfinite metric {tid} {key}")

            bs5 = int(b["s5_pass"])
            bs8 = int(b["modal_pass"])
            bj = int(b["joint_pass"])

            ns5 = int(r["s5_pass"])
            ns8 = int(r["modal_pass"])
            nj = int(r["joint_pass"])

            req(nj == int(bool(ns5 and ns8)),
                "Joint criterion mismatch")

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

            spectral_flags = (
                "CR_ABS", "CR_REG",
                "CI_ABS", "CI_REG", "OMEGA"
            )

            modal_flags = (
                "P_L2", "P_OVERLAP",
                "DP_OVERLAP", "MASK"
            )

            req(
                ns5 == int(not any(
                    flags[k] for k in spectral_flags
                )),
                "S5 recomputation mismatch"
            )

            req(
                ns8 == int(not any(
                    flags[k] for k in modal_flags
                )),
                "S8 recomputation mismatch"
            )

            violations.update(
                k for k, v in flags.items() if v
            )

            crfail = flags["CR_ABS"] or flags["CR_REG"]

            cifail = (
                flags["CI_ABS"] or flags["CI_REG"]
                or flags["OMEGA"]
            )

            if crfail and cifail:
                components["CR_AND_CI"] += 1
            elif crfail:
                components["CR_ONLY"] += 1
            elif cifail:
                components["CI_ONLY"] += 1

            if not bj and nj:
                change = "RECOVERED"
            elif bj and not nj:
                change = "REGRESSION"
            elif bj and nj:
                change = "STABLE_PASS"
            else:
                change = "STABLE_FAIL"

            changes[change] += 1
            categories[r["joint_category"]] += 1

            old_s5 += bs5
            old_s8 += bs8
            old_joint += bj

            new_s5 += ns5
            new_s8 += ns8
            new_joint += nj

            transitions.append({
                "variant": name,
                "parent": parent,
                "target_id": tid,
                "Mach": r["Mach"],
                "alpha": r["alpha"],
                "old_category": b["joint_category"],
                "new_category": r["joint_category"],
                "transition": change,
                "old_cr_abs": b["cr_abs_error"],
                "new_cr_abs": r["cr_abs_error"],
                "old_ci_abs": b["ci_abs_error"],
                "new_ci_abs": r["ci_abs_error"],
                "old_p_l2": b["p_rel_l2"],
                "new_p_l2": r["p_rel_l2"],
                "old_dp_overlap": b["dp_overlap"],
                "new_dp_overlap": r["dp_overlap"],
                "new_failed_criteria": "+".join(
                    k for k, v in flags.items() if v
                ) or "NONE"
            })

        summary = {
            "variant": name,
            "parent": parent,
            "n": task["n"],
            "old_s5": old_s5,
            "new_s5": new_s5,
            "old_s8": old_s8,
            "new_s8": new_s8,
            "old_joint": old_joint,
            "new_joint": new_joint,
            "delta_joint": new_joint - old_joint,
            "recovered": changes["RECOVERED"],
            "regressions": changes["REGRESSION"],
            "persistent_failures": changes["STABLE_FAIL"],
            "failure_components": dict(components),
            "criterion_violations": dict(violations),
            "joint_categories": dict(categories)
        }

        req(
            summary["delta_joint"] ==
            summary["recovered"] - summary["regressions"],
            "Transition inconsistency"
        )

        summaries.append(summary)

        print("\nVARIANT", name)
        print(json.dumps(summary, indent=2))

    req(len(transitions) == 135,
        "Total evaluation count mismatch")

    print("\n========== PINN_01 MODAL FAILURES ==========")

    for r in transitions:

        if (
            r["parent"] == "PINN_01"
            and r["old_category"] == "MODAL_ONLY_FAIL"
        ):
            print(
                r["variant"],
                "ID", r["target_id"],
                "OLD_DP", r["old_dp_overlap"],
                "NEW_DP", r["new_dp_overlap"],
                "NEW_CATEGORY", r["new_category"]
            )

    with (OUT / "POINTWISE_COMPARISON_135.csv").open(
        "x", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(transitions[0])
        )

        writer.writeheader()
        writer.writerows(transitions)

    save(
        OUT / "COMPARISON_REPORT.json",
        {
            "n_evaluations": 135,
            "variants": summaries,
            "baseline_joint": 1923,
            "baseline_spectral": 1928,
            "baseline_modal": 1995,
            "baseline_unchanged": True,
            "pointwise_sha256": sha(
                OUT / "POINTWISE_COMPARISON_135.csv"
            ),
            "automatic_variant_selection": False
        }
    )

    print("\nTARGETED_COMPARISON_PASS 135/135")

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
            and 0 <= args.index < 4,
            "Invalid worker index"
        )
        worker(args.index)
    else:
        report()

if __name__ == "__main__":
    main()

