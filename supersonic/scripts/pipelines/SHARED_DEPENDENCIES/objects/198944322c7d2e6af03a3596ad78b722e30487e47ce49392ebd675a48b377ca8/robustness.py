#!/usr/bin/env python3
import os
import sys
import re
import csv
import json
import copy
import math
import argparse
import hashlib
import importlib.util
from pathlib import Path
from collections import Counter

WORK = Path(os.environ["WORK"])
HOME = Path.home()

OUT = Path(os.environ["KH_ROBUST"])
TARGETED = Path(os.environ["KH_TARGETED"])

BASE = WORK / "KH_SUP_COMPOSITE17_FIX1_EVAL_V3_20261207"

COMPARISON = TARGETED / "EVAL_FIX1_V1"

MEGA = WORK / "KH_SUP_MEGA_ADAPTIVE_V1_20261129"
FOCUS = WORK / "KH_SUP_FOCUS5_ABLATIONS_V1_20261130"
LASTDAY = WORK / "KH_SUP_LASTDAY_ABLATIONS_V1_20261201"
DIRECT = WORK / "KH_SUP_SUB2SUP_DIRECT_H2A_V1_20261201"

SEEDS = [2345, 3456]

BASE_RATES = [2e-4, 1e-4, 5e-5, 5e-5]

SCHEDULES = {
    "base": BASE_RATES,
    "slow": [1e-4, 7e-5, 2.5e-5, 2.5e-5],
    "modal": [1.5e-4, 1.5e-4, 4e-5, 7e-5]
}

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

def pin(path):
    p = Path(path).resolve()
    req(p.is_file(), f"Missing file {p}")
    return {"path": str(p), "sha256": sha(p)}

def verify(item):
    p = Path(item["path"])
    req(p.is_file(), f"Missing file {p}")
    req(sha(p) == item["sha256"], f"SHA drift {p}")
    return p

def save(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")

def readcsv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def writecsv(path, rows):
    with Path(path).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def imported(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    req(spec and spec.loader, f"Import failed {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def source_entry(task, name):
    item = task["inputs"][name]
    verify(item)
    return item

def historical_command(campaign, run, cfgpath):
    """
    Recover only explicit historical full-run CLI arguments.
    No fallback to guessed defaults.
    """
    paths = set()

    roots = [
        campaign / "logs",
        campaign.parent / "logs",
        run / "logs",
    ]

    for root in roots:
        if root.is_dir():
            for pattern in ("*.out", "*.log", "*.txt"):
                paths.update(root.rglob(pattern))

    for root in (campaign, run):
        for pattern in ("*.out", "*.log", "*.sh", "*.sbatch"):
            paths.update(root.glob(pattern))

    flags = [
        "--prefit-steps", "--modal-steps", "--joint-steps",
        "--spectral-lr", "--modal-lr",
        "--joint-spectral-lr", "--joint-modal-lr",
        "--n-interior", "--n-boundary"
    ]

    results = {}

    for path in sorted(paths):

        if not path.is_file() or path.stat().st_size > 50_000_000:
            continue

        for line in path.read_text(errors="replace").splitlines():

            if "--config" not in line:
                continue

            if str(cfgpath) not in line and str(run) not in line:
                continue

            vals = []

            for flag in flags:
                match = re.search(
                    re.escape(flag) +
                    r"""[\s,'"=]+([-+]?[0-9.]+(?:[eE][-+]?\d+)?)""",
                    line
                )

                if not match:
                    break

                vals.append(float(match.group(1)))

            if len(vals) != len(flags):
                continue

            if min(vals[:3]) <= 3:
                continue

            signature = tuple(vals)

            results.setdefault(signature, []).append({
                "log": pin(path),
                "command": line
            })

    if len(results) != 1:
        print(
            "HISTORICAL_COMMAND_UNRESOLVED",
            campaign, "MATCHING_SIGNATURES", len(results)
        )
        return None

    values, evidence = next(iter(results.items()))

    return {
        "steps": list(map(int, values[:3])),
        "learning_rates": list(values[3:7]),
        "n_interior": int(values[7]),
        "n_boundary": int(values[8]),
        "evidence": evidence
    }

# ---------------------------------------------------------
# Freeze the reference atlas using existing pointwise data.
# ---------------------------------------------------------

def freeze_baseline():

    req(
        sha(BASE / "POINTWISE_FIX1_2000.csv") ==
        "0b962993edf74c8f13fc652697fb14771dad75ad0c914860347970407091c446",
        "Historical pointwise SHA drift"
    )

    req(
        sha(BASE / "REPORT.json") ==
        "0d07b0fcf304a59d668adca972e155800fa607ef4eab693e4fbbb8b9d293b3e7",
        "Historical report SHA drift"
    )

    comparison = load(COMPARISON / "COMPARISON_REPORT.json")

    req(comparison["n_evaluations"] == 135,
        "Comparison incomplete")

    req(
        sha(COMPARISON / "POINTWISE_COMPARISON_135.csv")
        == comparison["pointwise_sha256"],
        "Comparison SHA mismatch"
    )

    old = readcsv(BASE / "POINTWISE_FIX1_2000.csv")

    p04dir = COMPARISON / "P04_SPEC" / "workers"

    p04path = p04dir / "PINN_04.csv"
    meta = load(p04dir / "PINN_04.json")

    req(sha(p04path) == meta["pointwise_sha256"],
        "P04 comparison SHA drift")

    cert = load(
        TARGETED / "runs/P04_SPEC/COMPLETE_TARGETED.json"
    )

    verify(cert["best_checkpoint"])

    req(
        meta["checkpoint_sha256"] ==
        cert["best_checkpoint"]["sha256"],
        "P04 checkpoint provenance mismatch"
    )

    replacements = {
        r["target_id"]: r for r in readcsv(p04path)
    }

    original_ids = {
        r["target_id"] for r in old
        if r["parent"] == "PINN_04"
    }

    req(set(replacements) == original_ids,
        "P04 target identity drift")

    req(len(replacements) == 27, "P04 count mismatch")

    merged = []

    for row in old:

        if row["parent"] == "PINN_04":

            new = replacements[row["target_id"]]

            for key in (
                "parent", "Mach", "alpha",
                "cr_ref", "ci_ref", "mode_sha256"
            ):
                req(new[key] == row[key],
                    "Reference identity changed: " + key)

            merged.append(new)

        else:
            merged.append(row)

    req(len(merged) == 2000, "Incorrect reference count")
    req(len({r["target_id"] for r in merged}) == 2000,
        "Duplicate reference targets")

    req(
        all(r["modal_status"] == "EVALUATED" for r in merged),
        "Unassessed modal output"
    )

    counts = {
        "n": len(merged),
        "spectral_pass": sum(int(r["s5_pass"]) for r in merged),
        "modal_pass": sum(int(r["modal_pass"]) for r in merged),
        "joint_pass": sum(int(r["joint_pass"]) for r in merged),
        "categories": dict(Counter(
            r["joint_category"] for r in merged
        ))
    }

    req(
        (
            counts["spectral_pass"],
            counts["modal_pass"],
            counts["joint_pass"]
        ) == (1929, 1995, 1924),
        "Unexpected selected atlas results"
    )

    return merged, counts

# ---------------------------------------------------------
# Prepare the exact training matrix.
# ---------------------------------------------------------

def prepare():

    req(not (OUT / "PLAN.json").exists(),
        "Robustness campaign already prepared")

    oldplan = load(BASE / "PLAN.json")

    for label in (
        "script", "checkpoint_manifest",
        "pointwise_route", "fix1_csv"
    ):
        verify(oldplan[label])

    for item in oldplan["code"].values():
        verify(item)

    targeted_plan = load(TARGETED / "PLAN.json")
    target_module = imported(
        verify(targeted_plan["script"]),
        "robustness_targeted_prepare"
    )

    for item in targeted_plan["launchers"].values():
        verify(item)

    for item in targeted_plan["direct_sources"].values():
        verify(item)

    launchers = {
        "focus": pin(HOME / "KH_SUP_FOCUS5_ABLATION_CAMPAIGN_V1.py"),
        "mega": pin(HOME / "KH_SUP_MEGA_PARALLEL_V1.py"),
        "lastday": pin(HOME / "KH_SUP_LASTDAY_ABLATION_CAMPAIGN_V1.py"),
        "historical": pin(HOME / "kh_sup_n120_multisplit_train_v1.py"),
        "adapter": pin(HOME / "kh_sup_n160_joint_v5.py"),
    }

    expected_hashes = {
        "focus": "1f4c7ea8d77cef5aeec0dd91d75bdbf1f86054d4de2b4a42830d9195752d18e5",
        "mega": "e62e4b5b40f17ea20a3b98e641a24fbf84a19fe29c91d8aac5294b5f178aaad2",
        "lastday": "f9a806ee8a99d99f7414e47c52a7ad19aad67a234e7a2d2b0a111d2f5f6db383",
        "historical": "f1fe172f67a5661aa367cd82eab8bef3e4aa52a711b2690e06f22fbca022da04",
        "adapter": "43fa0f640d184746184d4cf92763d35bdcb6d8024c1197bafffcb779bb148181"
    }

    for name, digest in expected_hashes.items():
        req(launchers[name]["sha256"] == digest,
            "Historical launcher SHA drift: " + name)

    direct_plan = load(DIRECT / "PLAN.json")

    direct_sources = {}

    for rel, digest in direct_plan["source_sha256"].items():
        item = pin(DIRECT / rel)
        req(item["sha256"] == digest,
            "Direct source SHA drift: " + rel)
        direct_sources[rel] = item

    merged, counts = freeze_baseline()

    models = []

    for parent in oldplan["parents"]:

        selected = oldplan["models"][parent]

        checkpoint = verify(selected)
        candidate = selected["candidate"]

        run = checkpoint.parent
        cfgpath = run / "resolved_config.json"

        cfg = load(cfgpath)

        kind = None
        taskpath = None
        schedule = None

        steps = [2000, 4000, 4000]
        rates = None

        ni, nb = 1024, 96

        evidence = None
        selection = "best_joint_checkpoint.pt"

        if parent == "PINN_04":

            t = targeted_plan["tasks"][3]

            req(t["name"] == "P04_SPEC",
                "Wrong selected P04 training task")

            certpath = (
                TARGETED / "runs/P04_SPEC/COMPLETE_TARGETED.json"
            )

            cert = load(certpath)

            req(
                cert["plan_sha256"] ==
                sha(TARGETED / "PLAN.json"),
                "P04 training plan mismatch"
            )

            checkpoint = verify(cert["best_checkpoint"])
            cfgpath = verify(cert["config"])

            cfg = load(cfgpath)

            req(
                cfg == load(checkpoint.parent / "resolved_config.json"),
                "P04 effective configuration mismatch"
            )

            candidate = "P04_SPEC"
            kind = "targeted"

            steps = list(cert["steps"])
            rates = list(cert["learning_rates"])

            trainer = cert["trainer"]
            verify(trainer)

            evidence = pin(certpath)

        elif parent == "PINN_01":

            kind = "focus"

            taskpath = FOCUS / "tasks" / candidate / "TASK.json"
            t = load(taskpath)

            req(cfg == load(verify(t["config"])),
                "P01 effective configuration mismatch")

            trainer = source_entry(t, "trainer")

            rates = list(t["learning_rates"])
            steps = list(t["steps_full"])

        elif parent == "PINN_02":

            kind = "direct"

            original_config = (
                DIRECT / "tasks" / candidate / "config.json"
            )

            req(cfg == load(original_config),
                "P02 effective configuration mismatch")

            trainer = direct_sources["source/train_direct_v1.py"]

            evidence = historical_command(
                DIRECT, run, original_config
            )

            if evidence:
                rates = evidence["learning_rates"]
                steps = evidence["steps"]
                ni = evidence["n_interior"]
                nb = evidence["n_boundary"]

                req(steps == [2000, 4000, 4000],
                    "P02 budget differs from certificate")

        elif parent in ("PINN_05", "PINN_07"):

            kind = "lastday"

            taskpath = LASTDAY / "tasks" / candidate / "TASK.json"
            t = load(taskpath)

            req(cfg == load(verify(t["config"])),
                "LASTDAY effective configuration mismatch")

            trainer = source_entry(t, "trainer")

            rates = list(t["learning_rates"])
            steps = list(t["steps_full"])

        elif parent == "PINN_16":

            kind = "baseline"

            campaign = next(
                p for p in checkpoint.parents
                if p.name == "runs"
            ).parent

            taskpath = campaign / "TASKS.json"

            matches = [
                t for t in load(taskpath)
                if t.get("pinn_id") == parent
                and int(t.get("N", 0)) == 120
            ]

            req(len(matches) == 1,
                "Baseline training task ambiguous")

            t = matches[0]

            req(sha(t["config"]) == t["config_sha256"],
                "Baseline config SHA mismatch")

            req(cfg == load(t["config"]),
                "Baseline effective configuration mismatch")

            trainer = pin(t["trainer"])

            req(trainer["sha256"] == t["trainer_sha256"],
                "Baseline trainer SHA mismatch")

            evidence = historical_command(
                campaign, run, Path(t["config"])
            )

            if evidence:
                rates = evidence["learning_rates"]
                steps = evidence["steps"]
                ni = evidence["n_interior"]
                nb = evidence["n_boundary"]

            selection = "final_checkpoint.pt"

        else:

            kind = "mega"

            taskpath = MEGA / "tasks" / candidate / "TASK.json"
            t = load(taskpath)

            req(cfg == load(verify(t["inputs"]["config"])),
                "MEGA effective configuration mismatch")

            trainer = source_entry(t, "trainer")

            schedule = t["schedule"]
            rates = list(SCHEDULES[schedule])

            cert = load(run / "COMPLETE_MEGA.json")

            req(cert["steps"] == steps,
                "MEGA training budget mismatch")

        req(checkpoint.name == selection,
            "Checkpoint selection policy mismatch " + parent)

        req(int(cfg["seed"]) not in SEEDS,
            "New seed equals historical seed")

        anchors = target_module.audit_anchors(cfg)

        model = {
            "parent": parent,
            "candidate": candidate,
            "kind": kind,
            "config": pin(cfgpath),
            "reference_checkpoint": pin(checkpoint),
            "trainer": trainer,
            "task": pin(taskpath) if taskpath else None,
            "anchors": anchors,
            "steps": steps if rates is not None else None,
            "learning_rates": rates,
            "n_interior": ni,
            "n_boundary": nb,
            "selection": selection,
            "historical_command_evidence": evidence,
            "ready": rates is not None
        }

        models.append(model)

        print(
            "MODEL_READY" if model["ready"] else "MODEL_BLOCKED",
            parent, candidate,
            "ANCHORS", anchors["n"],
            "STEPS", model["steps"],
            "LR", rates
        )

    req(len(models) == 17, "Expected 17 models")

    req(
        sum(m["anchors"]["n"] for m in models) == 358,
        "Local anchor budget changed"
    )

    jobs = []

    for seed in SEEDS:
        for model in models:
            jobs.append({
                "index": len(jobs),
                "seed": seed,
                "parent": model["parent"],
                "model": model,
                "ready": model["ready"]
            })

    req(len(jobs) == 34, "Expected 34 tasks")

    ready = [str(j["index"]) for j in jobs if j["ready"]]
    blocked = [j["index"] for j in jobs if not j["ready"]]

    pointwise = OUT / "REFERENCE_ATLAS_POINTWISE_2000.csv"

    writecsv(pointwise, merged)

    counts["pointwise"] = pin(pointwise)

    counts["scientific_scope"] = (
        "POSTHOC_DEVELOPMENT_REFERENCE_ATLAS"
    )

    save(OUT / "REFERENCE_ATLAS_REPORT.json", counts)

    plan = {
        "protocol": "KH_SUP_ATLAS17_ROBUSTNESS_V1",
        "script": pin(Path(__file__)),
        "baseline_plan": pin(BASE / "PLAN.json"),
        "targeted_plan": pin(TARGETED / "PLAN.json"),
        "reference_report": pin(
            OUT / "REFERENCE_ATLAS_REPORT.json"
        ),
        "launchers": launchers,
        "direct_sources": direct_sources,
        "models": models,
        "jobs": jobs,
        "seeds": SEEDS,
        "n_jobs": 34,
        "ready_indices": ready,
        "blocked_indices": blocked,
        "new_classical_anchors": 0,
        "reference_test_supervision": False
    }

    save(OUT / "PLAN.json", plan)

    with (OUT / "READY_ARRAY.txt").open("x") as f:
        f.write(",".join(ready) + "\n")

    print("\n========== FINAL PREPARATION ==========")

    print("REFERENCE_ATLAS_S5", counts["spectral_pass"])
    print("REFERENCE_ATLAS_S8", counts["modal_pass"])
    print("REFERENCE_ATLAS_JOINT", counts["joint_pass"])
    print("REFERENCE_ATLAS_JOINT_PCT", counts["joint_pass"]/20)

    print("MODELS", len(models))
    print("LOCAL_ANCHORS", 358)
    print("TOTAL_TRAININGS", len(jobs))
    print("READY", len(ready))
    print("BLOCKED_INDICES", blocked)

    print("ROBUSTNESS_PREPARE_PASS")

# ---------------------------------------------------------
# Historical runtime recovery.
# ---------------------------------------------------------

def runtime(m, plan):

    kind = m["kind"]
    name = m["candidate"]

    if kind in ("targeted", "direct"):

        tp = load(verify(plan["targeted_plan"]))

        target = imported(
            verify(tp["script"]),
            "robustness_targeted_runtime"
        )

        index = 3 if kind == "targeted" else 2

        trainer = target.runtime(tp["tasks"][index], tp)

        if kind == "targeted":
            # P04_SPEC uses the modified spectral loss.
            trainer.spectral_loss = target.spectral_loss_new

        # For PINN_02, retain the original spectral loss.

    elif kind in ("focus", "lastday"):

        launcher = imported(
            verify(plan["launchers"][kind]),
            "robustness_" + kind
        )

        root = FOCUS if kind == "focus" else LASTDAY

        t, control, cfg = launcher.checktask(root, name)

        trainer, hist, pkg, source_root, n160 = (
            launcher.runtime(root, t, control)
        )

        os.chdir(pkg)

    elif kind == "mega":

        mega = imported(
            verify(plan["launchers"]["mega"]),
            "robustness_mega"
        )

        t = load(verify(m["task"]))

        _, hist, pkg = mega.runtime(MEGA, t)

        trainer = hist.get_module(
            str(verify(m["trainer"])),
            "robustness_mega_trainer"
        )

        os.chdir(pkg)

    elif kind == "baseline":

        hist = imported(
            verify(plan["launchers"]["historical"]),
            "robustness_baseline_runtime"
        )

        path = verify(m["trainer"])

        pkg = hist.setup({"trainer": str(path)})

        trainer = hist.get_module(
            str(path), "robustness_baseline_trainer"
        )

        os.chdir(pkg)

    else:
        raise RuntimeError("Unsupported runtime " + kind)

    req(
        Path(trainer.__file__).resolve()
        == verify(m["trainer"]).resolve(),
        "Trainer identity mismatch"
    )

    return trainer

# ---------------------------------------------------------
# Fresh training from the frozen configuration.
# ---------------------------------------------------------

def train(index, phase):

    import torch
    import pandas as pd
    import numpy as np

    req(torch.cuda.is_available(), "CUDA unavailable")

    plan = load(OUT / "PLAN.json")

    verify(plan["script"])
    verify(plan["baseline_plan"])
    verify(plan["targeted_plan"])

    for item in plan["launchers"].values():
        verify(item)

    for item in plan["direct_sources"].values():
        verify(item)

    j = plan["jobs"][index]
    m = j["model"]

    req(j["index"] == index, "Job index mismatch")
    req(j["ready"], "Historical CLI arguments unresolved")

    parent = m["parent"]
    seed = j["seed"]

    if m["task"]:
        verify(m["task"])

    anchor_manifest = m["anchors"]

    verify(anchor_manifest["dataset"])
    verify(anchor_manifest["modal_index"])

    for a in anchor_manifest["anchors"]:
        verify(a["mode"])

    folder = "pilot_runs" if phase == "pilot" else "runs"

    dest = OUT / folder / f"SEED_{seed}" / parent

    req(not dest.exists(), "Refusing overwrite " + str(dest))

    if phase == "full":

        pilot = load(
            OUT / "pilot_runs" / f"SEED_{seed}" /
            parent / "COMPLETE_ROBUSTNESS.json"
        )

        req(pilot["phase"] == "pilot", "Invalid pilot certificate")

        req(pilot["plan_sha256"] == sha(OUT / "PLAN.json"),
            "Pilot plan changed")

    cfg = load(verify(m["config"]))

    # Only training seed and output path may differ.
    cfg["seed"] = seed
    cfg["output_dir"] = str(dest)

    steps = [3, 3, 3] if phase == "pilot" else m["steps"]
    lr = m["learning_rates"]

    trainer = runtime(m, plan)

    cfgdir = OUT / "configs" / phase / f"SEED_{seed}"

    cfgdir.mkdir(parents=True, exist_ok=True)

    cfgpath = cfgdir / f"{parent}.json"

    save(cfgpath, cfg)

    sys.argv = [
        str(trainer.__file__),
        "--config", str(cfgpath),
        "--output-dir", str(dest),
        "--device", "cuda",
        "--prefit-steps", str(steps[0]),
        "--modal-steps", str(steps[1]),
        "--joint-steps", str(steps[2]),
        "--spectral-lr", str(lr[0]),
        "--modal-lr", str(lr[1]),
        "--joint-spectral-lr", str(lr[2]),
        "--joint-modal-lr", str(lr[3]),
        "--n-interior", str(m["n_interior"]),
        "--n-boundary", str(m["n_boundary"]),
        "--print-every", "1" if phase == "pilot" else "500"
    ]

    print(
        "ROBUSTNESS_START",
        index, parent, "SEED", seed,
        "PHASE", phase, "STEPS", steps,
        "ANCHORS", anchor_manifest["n"],
        flush=True
    )

    print("TRAINING_COMMAND", sys.argv, flush=True)

    # Original trainer builds a fresh network internally.
    # No checkpoint is passed to the trainer.
    trainer.main()

    initial = dest / "initial_checkpoint.pt"
    best = dest / "best_joint_checkpoint.pt"
    final = dest / "final_checkpoint.pt"

    req(
        all(p.is_file() for p in (initial, best, final)),
        "Incomplete checkpoint outputs"
    )

    selected = dest / m["selection"]

    req(load(dest / "resolved_config.json") == cfg,
        "Resolved configuration drift")

    ck = torch.load(
        selected, map_location="cpu", weights_only=False
    )

    req(ck["config"] == cfg,
        "Checkpoint configuration drift")

    model = trainer.build_model(cfg)

    model.load_state_dict(
        ck["model_state_dict"], strict=True
    )

    req(
        all(bool(torch.isfinite(p).all())
            for p in model.parameters()),
        "Nonfinite checkpoint parameters"
    )

    histpath = dest / "training_history.csv"
    history = pd.read_csv(histpath)

    expected = {
        "spectral_prefit": steps[0],
        "modal_frozen_spectrum": steps[1],
        "joint": steps[2]
    }

    for stage, count in expected.items():

        rows = history[history["stage"] == stage]

        req(len(rows) == count,
            "Incomplete stage " + stage)

        req(
            set(rows["step"].astype(int)) ==
            set(range(1, count+1)),
            "Missing or duplicate training steps " + stage
        )

        req(np.isfinite(rows["loss"]).all(),
            "Nonfinite training loss " + stage)

    policy = load(dest / "checkpoint_selection.json")

    req(policy.get("test_audited") is False,
        "Historical test split exposed")

    save(
        dest / "COMPLETE_ROBUSTNESS.json",
        {
            "index": index,
            "parent": parent,
            "candidate": m["candidate"],
            "seed": seed,
            "phase": phase,
            "steps": steps,
            "learning_rates": lr,
            "n_anchors": anchor_manifest["n"],
            "plan_sha256": sha(OUT / "PLAN.json"),
            "trainer": pin(trainer.__file__),
            "config": pin(cfgpath),
            "history": pin(histpath),
            "initial_checkpoint": pin(initial),
            "best_checkpoint": pin(best),
            "final_checkpoint": pin(final),
            "selected_checkpoint": pin(selected),
            "selection_policy": m["selection"],
            "test_audited": False
        }
    )

    print(
        "ROBUSTNESS_TRAINING_PASS",
        parent, seed, phase, sum(steps),
        flush=True
    )

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["prepare", "pilot", "full"],
        required=True
    )

    parser.add_argument("--index", type=int)

    args = parser.parse_args()

    if args.stage == "prepare":
        prepare()
    else:
        req(
            args.index is not None
            and 0 <= args.index < 34,
            "Invalid training index"
        )
        train(args.index, args.stage)

if __name__ == "__main__":
    main()

