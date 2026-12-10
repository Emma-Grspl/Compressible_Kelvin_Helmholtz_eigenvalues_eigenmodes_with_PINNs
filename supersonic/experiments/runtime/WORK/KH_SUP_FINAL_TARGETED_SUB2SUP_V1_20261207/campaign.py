#!/usr/bin/env python3
import os
import sys
import ast
import csv
import copy
import json
import hashlib
import inspect
import argparse
import importlib.util
import textwrap
from pathlib import Path

WORK = Path(os.environ["WORK"])
HOME = Path.home()

OUT = Path(os.environ["KH_TARGETED"])

MEGA = WORK / "KH_SUP_MEGA_ADAPTIVE_V1_20261129"
FOCUS = WORK / "KH_SUP_FOCUS5_ABLATIONS_V1_20261130"
DIRECT = WORK / "KH_SUP_SUB2SUP_DIRECT_H2A_V1_20261201"

EVAL = WORK / "KH_SUP_COMPOSITE17_FIX1_EVAL_V3_20261207"

EXPERIMENTS = [
    ("P01_SPEC", "PINN_01", "riccati"),
    ("P01_SPEC_PSCALED", "PINN_01", "direct"),
    ("P02_SPEC", "PINN_02", "direct"),
    ("P04_SPEC", "PINN_04", "riccati"),
]

PILOT = [3, 3, 3]
FULL = [6000, 4000, 4000]

EXPECTED = {
    "PINN_01": ("P01_WIDTH_X1P5", 23, 261103),
    "PINN_02": ("P02_DIRECT_P_SCALED", 12, 261201),
    "PINN_04": ("L04_N120_A", 16, 261401),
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

def save(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")

def pin(path):
    path = Path(path).resolve()
    req(path.is_file(), f"Missing file {path}")
    return {"path": str(path), "sha256": sha(path)}

def verify(item):
    path = Path(item["path"])
    req(path.is_file(), f"Missing {path}")
    req(sha(path) == item["sha256"],
        f"SHA drift {path}")
    return path

def readcsv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def key(row):
    return (
        round(float(row["Mach"]), 9),
        round(float(row["alpha"]), 9)
    )

def imported(path, name):
    path = Path(path)
    spec = importlib.util.spec_from_file_location(name, path)
    req(spec is not None and spec.loader is not None,
        f"Import specification failed: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def audit_anchors(cfg):

    n = int(cfg["n_spectral_anchors"])

    req(n == int(cfg["n_modal_anchors"]),
        "Unequal spectral and modal budgets")

    req(cfg.get("use_modal_supervision", False),
        "Modal supervision disabled")

    req(cfg.get("use_spectral_supervision", False),
        "Spectral supervision disabled")

    dataset = pin(cfg["dataset_file"])
    index = pin(cfg["modal_reference_index"])

    rows = readcsv(dataset["path"])

    anchors = [
        r for r in rows
        if str(r["usable_as_training_anchor"]).strip().lower()
           in ("true", "1", "1.0", "yes", "y")
    ]

    req(len(anchors) == n,
        f"Expected {n} training anchors, got {len(anchors)}")

    req(all(r["mach_split"] == "train" for r in anchors),
        "Non-TRAIN anchor detected")

    coords = [key(r) for r in anchors]

    req(len(set(coords)) == n,
        "Duplicated training coordinates")

    modal_rows = readcsv(index["path"])

    modes = []

    for row in anchors:

        loc = key(row)

        matches = [
            x for x in modal_rows if key(x) == loc
        ]

        req(len(matches) == 1,
            f"Missing or ambiguous complete mode {loc}")

        m = matches[0]

        mode_path = Path(m["mode_npz"])

        req(mode_path.is_absolute(),
            f"Nonabsolute modal reference {mode_path}")

        item = pin(mode_path)

        # Verify a declared historical digest when available.
        for field in (
            "mode_sha256",
            "mode_npz_sha256",
            "sha256"
        ):
            if m.get(field):
                req(item["sha256"] == m[field],
                    f"Historical mode SHA mismatch {loc}")

        modes.append({
            "Mach": loc[0],
            "alpha": loc[1],
            "cr": float(row["cr"]),
            "ci": float(row["ci"]),
            "mode": item,
        })

    return {
        "dataset": dataset,
        "modal_index": index,
        "n": n,
        "anchors": modes
    }

# ----------------------------------------------------------
# Prepare a fixed training-only manifest.
# ----------------------------------------------------------

def prepare():

    req(not (OUT / "PLAN.json").exists(),
        "Campaign already prepared")

    evplan = load(EVAL / "PLAN.json")

    directplan = load(DIRECT / "PLAN.json")

    direct_sources = {}

    for rel, expected in directplan["source_sha256"].items():

        item = pin(DIRECT / rel)

        req(item["sha256"] == expected,
            f"Direct source SHA drift: {rel}")

        direct_sources[rel] = item

    launchers = {
        "focus": pin(HOME / "KH_SUP_FOCUS5_ABLATION_CAMPAIGN_V1.py"),
        "mega": pin(HOME / "KH_SUP_MEGA_PARALLEL_V1.py"),
        "historical": pin(HOME / "kh_sup_n120_multisplit_train_v1.py"),
        "adapter": pin(HOME / "kh_sup_n160_joint_v5.py"),
    }

    baselines = {}

    for parent, (candidate, n, seed) in EXPECTED.items():

        selected = evplan["models"][parent]

        req(selected["candidate"] == candidate,
            f"Baseline selection drift {parent}")

        ckpt = verify(selected)

        cfgpath = ckpt.parent / "resolved_config.json"
        cfg = load(cfgpath)

        req(int(cfg["seed"]) == seed,
            f"Historical seed mismatch {parent}")

        req(
            cfg["n_spectral_anchors"] ==
            cfg["n_modal_anchors"] == n,
            f"Anchor budget mismatch {parent}"
        )

        provenance = {
            "checkpoint": pin(ckpt),
            "config": pin(cfgpath),
            "training_inputs": audit_anchors(cfg)
        }

        if parent == "PINN_01":

            taskpath = (
                FOCUS / "tasks/P01_WIDTH_X1P5/TASK.json"
            )

            task = load(taskpath)

            req(cfg == load(verify(task["config"])),
                "P01 effective configuration mismatch")

            provenance["task"] = pin(taskpath)

            provenance["trainer"] = pin(
                verify(task["inputs"]["trainer"])
            )

            lr = list(map(float, task["learning_rates"]))

        elif parent == "PINN_04":

            taskpath = MEGA / "tasks/L04_N120_A/TASK.json"
            task = load(taskpath)

            req(cfg == load(verify(task["inputs"]["config"])),
                "P04 effective configuration mismatch")

            provenance["task"] = pin(taskpath)

            provenance["trainer"] = pin(
                verify(task["inputs"]["trainer"])
            )

            req(task["schedule"] == "base",
                "Unexpected PINN_04 schedule")

            lr = [2e-4, 1e-4, 5e-5, 5e-5]

        else:

            original = (
                DIRECT / "tasks/P02_DIRECT_P_SCALED/config.json"
            )

            req(cfg == load(original),
                "P02 effective configuration mismatch")

            req(cfg["modal_representation"] == "p_scaled",
                "Incorrect direct representation")

            provenance["trainer"] = direct_sources[
                "source/train_direct_v1.py"
            ]

            # Explicit experimental choice: base CLI rates.
            lr = [2e-4, 1e-4, 5e-5, 5e-5]

        provenance["learning_rates"] = lr

        baselines[parent] = provenance

        print(
            "BASELINE_PASS", parent,
            candidate, "ANCHORS", n,
            "SEED", seed,
            "LR", lr
        )

    tasks = []

    for name, parent, representation in EXPERIMENTS:

        base = baselines[parent]

        cfg = load(base["config"]["path"])

        original_model = copy.deepcopy(cfg["model"])

        cfg["loss_weights"]["spectral"] = 200.0

        if representation == "direct":

            if parent == "PINN_01":
                # Transfer only the direct modal formulation.
                # Preserve P01 geometry, architecture dimensions,
                # dataset, reference index and seed.
                p02 = load(
                    baselines["PINN_02"]["config"]["path"]
                )

                cfg["modal_representation"] = "p_scaled"

                cfg["direct_loss_weights"] = copy.deepcopy(
                    p02["direct_loss_weights"]
                )

            cfg["direct_loss_weights"]["spectral"] = 200.0

        req(cfg["model"] == original_model,
            "Unexpected architecture dimension change")

        old = load(base["config"]["path"])

        for field in (
            "dataset_file",
            "modal_reference_index",
            "n_spectral_anchors",
            "n_modal_anchors",
            "seed",
            "mach_min",
            "mach_max",
            "alpha_min",
            "alpha_max",
        ):
            req(cfg[field] == old[field],
                f"Scientific input drift: {name} {field}")

        task = {
            "name": name,
            "parent": parent,
            "representation": representation,
            "config": cfg,
            "baseline": base,
            "steps_full": FULL,
            "steps_pilot": PILOT,
            "learning_rates": base["learning_rates"],
        }

        tasks.append(task)

        print(
            "TASK_PREPARED", name,
            "REPRESENTATION", representation,
            "N", cfg["n_spectral_anchors"],
            "STEPS", FULL
        )

    plan = {
        "protocol": "FINAL_TARGETED_SUB2SUP_V1",
        "script": pin(Path(__file__)),
        "tasks": tasks,
        "launchers": launchers,
        "direct_sources": direct_sources,
        "spectral_floor": 0.05,
        "spectral_cap": 0.10,
        "log_ci_weight": 0.25,
        "joint_spectral_weight": 200.0,
        "new_classical_anchors": 0,
        "reference_test_supervision": False,
        "historical_sources_modified": False
    }

    save(OUT / "PLAN.json", plan)

    print("PREPARE_PASS 4/4")
    print("NO_NEW_CLASSICAL_ANCHORS")
    print("NO_REF2000_LABELS_USED")

# ----------------------------------------------------------
# New training loss, injected only into this Python process.
# ----------------------------------------------------------

def spectral_loss_new(model, targets):

    import torch

    cr_pred, ci_pred = model.get_spectrum(
        targets["alpha"]
    )

    cr_ref = targets["cr"]
    ci_ref = targets["ci"]

    dr = cr_ref.abs().clamp(min=0.05, max=0.10)
    di = ci_ref.abs().clamp(min=0.05, max=0.10)

    loss_r = ((cr_pred-cr_ref)/dr).square().mean()
    loss_i = ((ci_pred-ci_ref)/di).square().mean()

    eps = 1e-6

    loss_log = (
        torch.log(ci_pred + eps)
        - torch.log(ci_ref + eps)
    ).square().mean()

    return loss_r + loss_i + 0.25*loss_log

def function_body(source, name):

    tree = ast.parse(textwrap.dedent(source))

    node = next(
        x for x in tree.body
        if isinstance(x, ast.FunctionDef)
        and x.name == name
    )

    return [
        ast.dump(x, include_attributes=False)
        for x in node.body
    ]

# ----------------------------------------------------------
# Recover the exact historical runtime.
# ----------------------------------------------------------

def runtime(task, plan):

    parent = task["parent"]

    if task["representation"] == "direct":

        for item in plan["direct_sources"].values():
            verify(item)

        source = DIRECT / "source"

        sys.path.insert(0, str(source))
        os.chdir(source)

        trainer = imported(
            source / "train_direct_v1.py",
            "targeted_direct_trainer"
        )

        return trainer

    if parent == "PINN_01":

        camp = imported(
            verify(plan["launchers"]["focus"]),
            "targeted_focus_runtime"
        )

        t, control, cfg = camp.checktask(
            FOCUS, "P01_WIDTH_X1P5"
        )

        trainer, hist, pkg, mega_root, n160 = camp.runtime(
            FOCUS, t, control
        )

    elif parent == "PINN_04":

        mega = imported(
            verify(plan["launchers"]["mega"]),
            "targeted_mega_runtime"
        )

        t = load(
            verify(task["baseline"]["task"])
        )

        _, hist, pkg = mega.runtime(MEGA, t)

        trainer = hist.get_module(
            t["inputs"]["trainer"]["path"],
            "targeted_p04_trainer"
        )

    else:
        raise RuntimeError("Unsupported Riccati parent")

    req(
        Path(trainer.__file__).resolve()
        == verify(task["baseline"]["trainer"]).resolve(),
        "Historical trainer identity mismatch"
    )

    os.chdir(pkg)

    return trainer

# ----------------------------------------------------------
# One complete training, pilot or full.
# ----------------------------------------------------------

def run(index, phase):

    import torch
    import pandas as pd
    import numpy as np

    req(torch.cuda.is_available(), "CUDA unavailable")

    plan = load(OUT / "PLAN.json")

    verify(plan["script"])

    for item in plan["launchers"].values():
        verify(item)

    task = plan["tasks"][index]

    name = task["name"]

    root = OUT / (
        "pilot_runs" if phase == "pilot" else "runs"
    )

    dest = root / name

    req(not dest.exists(),
        f"Refuse overwrite {dest}")

    if phase == "full":
        req(
            (OUT / "pilot_runs" / name /
             "COMPLETE_TARGETED.json").is_file(),
            f"Pilot not validated: {name}"
        )

    base = task["baseline"]

    verify(base["config"])

    inputs = base["training_inputs"]

    verify(inputs["dataset"])
    verify(inputs["modal_index"])

    for item in inputs["anchors"]:
        verify(item["mode"])

    cfg = copy.deepcopy(task["config"])
    cfg["output_dir"] = str(dest)

    print(
        "TRAINING_START", name, phase,
        "SEED", cfg["seed"],
        "ANCHORS", inputs["n"],
        flush=True
    )

    trainer = runtime(task, plan)

    # Check that the actual historical loss matches the
    # archived expression inspected in the audit.
    helper = verify(
        plan["direct_sources"][
            "source/kh_direct_historical_helpers_v1.py"
        ]
    )

    expected_body = function_body(
        helper.read_text(), "spectral_loss"
    )

    actual_body = function_body(
        inspect.getsource(trainer.spectral_loss),
        "spectral_loss"
    )

    req(
        actual_body == expected_body,
        "Actual historical loss differs from inspected loss"
    )

    print("HISTORICAL_SPECTRAL_LOSS_AST_PASS", flush=True)

    # Both prefit and joint explicitly call this module-level
    # function. Internal physical losses are unchanged.
    trainer.spectral_loss = spectral_loss_new

    configs = OUT / "configs"
    configs.mkdir(exist_ok=True)

    cfgpath = configs / f"{name}_{phase}.json"

    save(cfgpath, cfg)

    steps = task[
        "steps_pilot" if phase == "pilot" else "steps_full"
    ]

    lr = task["learning_rates"]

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
        "--n-interior", "1024",
        "--n-boundary", "96",
        "--print-every", "1" if phase == "pilot" else "500"
    ]

    print("TRAINING_COMMAND", sys.argv, flush=True)

    # Fresh model initialization inside the original main().
    # No pretrained checkpoint is injected.
    trainer.main()

    best = dest / "best_joint_checkpoint.pt"
    final = dest / "final_checkpoint.pt"
    initial = dest / "initial_checkpoint.pt"

    req(
        all(p.is_file() for p in (best, final, initial)),
        "Incomplete training checkpoint outputs"
    )

    ck = torch.load(
        best, map_location="cpu", weights_only=False
    )

    req(ck.get("stage") == "joint",
        "Best checkpoint is not joint")

    req(ck["config"] == cfg,
        "Checkpoint configuration drift")

    model = trainer.build_model(cfg)
    model.load_state_dict(
        ck["model_state_dict"], strict=True
    )

    req(
        all(
            bool(torch.isfinite(p).all())
            for p in model.parameters()
        ),
        "Nonfinite checkpoint parameters"
    )

    history = pd.read_csv(dest / "training_history.csv")

    expected = {
        "spectral_prefit": steps[0],
        "modal_frozen_spectrum": steps[1],
        "joint": steps[2],
    }

    for stage, count in expected.items():

        local = history[history["stage"] == stage]

        req(len(local) == count,
            f"Incomplete stage {stage}")

        req(
            set(local["step"].astype(int)) ==
            set(range(1, count+1)),
            f"Missing or duplicated steps {stage}"
        )

        req(np.isfinite(local["loss"]).all(),
            f"Nonfinite loss {stage}")

    selection = load(dest / "checkpoint_selection.json")

    req(selection.get("test_audited") is False,
        "Test audit must remain disabled")

    req(
        Path(selection["selected_checkpoint"]).resolve()
        == best.resolve(),
        "Unexpected checkpoint selection"
    )

    req(
        load(dest / "resolved_config.json") == cfg,
        "Resolved configuration mismatch"
    )

    save(
        dest / "COMPLETE_TARGETED.json",
        {
            "name": name,
            "parent": task["parent"],
            "phase": phase,
            "representation": task["representation"],
            "seed": cfg["seed"],
            "n_full_anchors": inputs["n"],
            "steps": steps,
            "learning_rates": lr,
            "plan_sha256": sha(OUT / "PLAN.json"),
            "trainer": pin(trainer.__file__),
            "config": pin(cfgpath),
            "initial_checkpoint": pin(initial),
            "best_checkpoint": pin(best),
            "final_checkpoint": pin(final),
            "fresh_initialization": True,
            "test_audited": False
        }
    )

    print(
        "TRAINING_PASS", name, phase,
        "STEPS", sum(steps),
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
            and 0 <= args.index < 4,
            "Invalid task index"
        )

        run(args.index, args.stage)

if __name__ == "__main__":
    main()

