from __future__ import annotations

import ast
import csv
import json
import math
import time
import hashlib
import importlib.util
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import torch

ROOT = Path.home() / "Documents/KH_ARTICLE_SUPERSONIC"

OUT = ROOT / (
    "09_ARTICLE_ASSETS/"
    "ROUTING_GEOMETRIC_COMPARISON_V1"
)

RUN = OUT / "INFERENCE_V1"

F04 = ROOT / (
    "09_ARTICLE_ASSETS/GENERATION_SCRIPTS/"
    "export_f04_neural_fields.py"
)

REG = ROOT / "06_MANIFESTS/MODEL_REGISTRY.csv"
REF = ROOT / "03_REFERENCES/REF2000_CLASSICAL_2000.csv"

ATLASES = ["REFERENCE", "SEED_2345", "SEED_3456"]

EXPECTED = {
    "REFERENCE": (1929, 1995, 1924),
    "SEED_2345": (1858, 2000, 1858),
    "SEED_3456": (1877, 1996, 1877),
}

METRICS = (
    "cr_abs_error",
    "ci_abs_error",
    "cr_relative_error",
    "ci_relative_error",
    "omega_i_abs_error",
    "p_rel_l2",
    "p_overlap",
    "dp_overlap",
)

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def require(condition, message):
    if not condition:
        raise RuntimeError("STOP: " + str(message))

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def read(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    require(bool(rows), f"Empty output: {path}")
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def write_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")

require(not RUN.exists(), f"Output already exists: {RUN}")

print("=" * 72)
print("1. INPUT PROVENANCE")
print("=" * 72)

geometry_manifest = json.loads(
    (OUT / "GEOMETRY_MANIFEST.json").read_text()
)

for path, expected in geometry_manifest["inputs"].items():
    require(sha(Path(path)) == expected, f"Input drift: {path}")

for name, expected in geometry_manifest["outputs"].items():
    require(sha(OUT / name) == expected, f"Geometry drift: {name}")

print("GEOMETRY_MANIFEST_PASS", flush=True)

f04_checks = json.loads(
    (
        ROOT / "09_ARTICLE_ASSETS/FIGURES/F04/data/"
        "F04_REPRODUCTION_CHECKS.json"
    ).read_text()
)

require(f04_checks["status"] == "PASS", "F04 status")

for relative, expected in f04_checks["source_hashes"].items():
    require(
        sha(ROOT / relative) == expected,
        f"F04 source drift: {relative}"
    )

print("F04_SOURCE_PROVENANCE_PASS", flush=True)

registry = {
    (r["atlas"], r["parent"]): r
    for r in read(REG)
}

refs = {
    int(r["target_id"]): r
    for r in read(REF)
}

routes = {
    int(r["target_id"]): r
    for r in read(OUT / "GEOMETRIC_ROUTING_2000.csv")
}

plan = read(OUT / "INFERENCE_PLAN.csv")

require(len(registry) == 51, "Registry size")
require(len(refs) == len(routes) == 2000, "Reference size")
require(set(refs) == set(routes), "Reference identifiers")
require(len(plan) == 2778, "Unexpected inference plan size")

changed_ids = {
    tid for tid, r in routes.items()
    if int(r["changed"]) == 1
}

require(len(changed_ids) == 926, "Changed target count")

expected_keys = {
    (atlas, tid)
    for atlas in ATLASES
    for tid in changed_ids
}

actual_keys = {
    (r["atlas"], int(r["target_id"]))
    for r in plan
}

require(
    len(actual_keys) == len(plan)
    and actual_keys == expected_keys,
    "Incomplete inference plan"
)

archived = {}

for atlas in ATLASES:

    rows = read(
        ROOT / f"04_RESULTS/{atlas}/POINTWISE_FIX1_2000.csv"
    )

    archived[atlas] = {
        int(r["target_id"]): r for r in rows
    }

    require(len(rows) == 2000, atlas)
    require(set(archived[atlas]) == set(refs), atlas)

    for tid, old in archived[atlas].items():

        route = routes[tid]
        ref = refs[tid]

        model = registry[(atlas, old["parent"])]

        require(
            old["parent"] == route["old_parent"],
            f"Historical route drift {atlas} {tid}"
        )

        require(
            old["checkpoint_sha256"] ==
            model["checkpoint_sha256"],
            f"Historical checkpoint drift {atlas} {tid}"
        )

        require(
            old["mode_sha256"] == ref["mode_sha256"],
            f"Historical mode drift {atlas} {tid}"
        )

        require(
            float(old["Mach"]) == float(ref["Mach"])
            and float(old["alpha"]) == float(ref["alpha"]),
            f"Historical coordinate drift {atlas} {tid}"
        )

print("HISTORICAL_INPUTS_PASS", flush=True)

print("\n" + "=" * 72)
print("2. LOAD FROZEN ARCHITECTURES")
print("=" * 72)

spec = importlib.util.spec_from_file_location(
    "routing_f04_adapter", F04
)

adapter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = adapter
spec.loader.exec_module(adapter)

global_module, direct_module = adapter.load_architectures()

models = {}
checkpoint_stages = {}
checkpoint_paths = {}

def build_model(target, global_module, direct_module):

    atlas = target["atlas"]
    parent = target["parent"]
    key = (atlas, parent)

    row = registry[key]

    require(
        target["checkpoint_sha256"] == row["checkpoint_sha256"],
        f"Requested checkpoint mismatch: {key}"
    )

    if key in models:
        return models[key]

    ckpt_path = ROOT / row["checkpoint_path"]

    require(ckpt_path.is_file(), f"Missing: {ckpt_path}")
    require(
        sha(ckpt_path) == row["checkpoint_sha256"],
        f"Checkpoint SHA drift: {key}"
    )

    checkpoint = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False
    )

    checkpoint_stages[key] = repr(
        checkpoint.get("stage")
    )

    print(
        "CHECKPOINT_STAGE_METADATA:",
        atlas,
        parent,
        checkpoint_stages[key],
        flush=True
    )

    config = checkpoint["config"]

    for field in (
        "mach_min", "mach_max", "alpha_min", "alpha_max"
    ):
        require(
            math.isclose(
                float(config[field]),
                float(row[field]),
                abs_tol=1e-12,
                rel_tol=0.0
            ),
            f"Geometry mismatch: {key} {field}"
        )

    kwargs = adapter.model_kwargs(config)

    if parent == "PINN_02":

        require(
            config.get("modal_representation") == "p_scaled",
            f"Direct representation mismatch: {key}"
        )

        model = direct_module.KHSupersonicDirectPINN(
            variant=config["modal_representation"],
            **kwargs
        )

    else:

        require(
            config.get("modal_representation") != "p_scaled",
            f"Unexpected direct representation: {key}"
        )

        model = global_module.KHSupersonicGlobalPINN(
            **kwargs
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.cpu().eval()
    model.requires_grad_(False)

    models[key] = (model, ckpt_path, config)
    checkpoint_paths[key] = ckpt_path

    print("MODEL_LOAD_PASS:", atlas, parent, flush=True)

    return models[key]

# Reuse the exact F04 inference body up to its historical
# reproduction checks. No F04 output function is executed.

tree = ast.parse(F04.read_text())

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "infer_one"
]

require(len(functions) == 1, "F04 infer_one not unique")

original = functions[0]

cut = None

for i, statement in enumerate(original.body):

    if isinstance(statement, ast.Assign):

        if any(
            isinstance(t, ast.Name)
            and t.id == "spectral_delta"
            for t in statement.targets
        ):
            cut = i
            break

require(cut is not None, "F04 inference boundary missing")

original.name = "infer_frozen_core"

original.body = original.body[:cut] + [
    ast.Return(
        value=ast.Tuple(
            elts=[
                ast.Name(id="cr_pred", ctx=ast.Load()),
                ast.Name(id="ci_pred", ctx=ast.Load()),
                ast.Name(id="metrics", ctx=ast.Load()),
            ],
            ctx=ast.Load()
        )
    )
]

module = ast.fix_missing_locations(
    ast.Module(body=[original], type_ignores=[])
)

namespace = dict(vars(adapter))
namespace["build_model"] = build_model

exec(
    compile(module, str(F04), "exec"),
    namespace
)

infer_core = namespace["infer_frozen_core"]

print("F04_INFERENCE_CORE_LOADED", flush=True)

def target_spec(atlas, parent, tid):

    ref = refs[tid]
    row = registry[(atlas, parent)]

    return {
        "atlas": atlas,
        "parent": parent,
        "candidate": row["candidate"],
        "Mach": float(ref["Mach"]),
        "alpha": float(ref["alpha"]),
        "checkpoint_sha256": row["checkpoint_sha256"],
        "mode_sha256": ref["mode_sha256"],
    }

def spectral_metrics(cr, ci, ref):

    dr = abs(cr - float(ref["cr"]))
    di = abs(ci - float(ref["ci"]))

    rr = dr / max(abs(float(ref["cr"])), 0.05)
    ri = di / max(abs(float(ref["ci"])), 0.05)

    omega = float(ref["alpha"]) * di

    s5 = int(
        dr <= 0.01
        and rr <= 0.10
        and di <= 0.01
        and ri <= 0.10
        and omega <= 0.002
    )

    return {
        "cr_abs_error": dr,
        "ci_abs_error": di,
        "cr_relative_error": rr,
        "ci_relative_error": ri,
        "omega_i_abs_error": omega,
        "s5_pass": s5,
    }

def infer(atlas, parent, tid):

    target = target_spec(atlas, parent, tid)

    # Verify that the F04 mode path is the canonical one.
    reference_path = (
        adapter.REF_ROOT / refs[tid]["mode_file"]
    )

    require(
        reference_path ==
        adapter.REF_ROOT / f"points/ID{tid:04d}/mode_strict.npz",
        f"Reference path mismatch: {tid}"
    )

    start = time.perf_counter()

    cr, ci, metrics = infer_core(
        tid,
        target,
        global_module,
        direct_module,
        archived[atlas][tid]
    )

    elapsed = time.perf_counter() - start

    require(
        math.isfinite(cr) and math.isfinite(ci),
        f"Nonfinite spectrum: {atlas} {tid}"
    )

    for field in ("p_rel_l2", "p_overlap", "dp_overlap"):
        require(
            math.isfinite(metrics[field]),
            f"Nonfinite modal metric: {atlas} {tid} {field}"
        )

    spectral = spectral_metrics(cr, ci, refs[tid])

    joint = int(
        spectral["s5_pass"] and metrics["modal_pass"]
    )

    return {
        "cr_pred": cr,
        "ci_pred": ci,
        **spectral,
        **metrics,
        "joint_pass": joint,
        "local_evaluation_wall_s": elapsed,
    }

print("\n" + "=" * 72)
print("3. HISTORICAL REPRODUCTION")
print("=" * 72)

# Reproduction controls cover every checkpoint.
# Select first/last coordinates and the cases nearest
# spectral and modal acceptance boundaries.

def spectral_margin(r):

    values = [
        float(r["cr_abs_error"]) / 0.01,
        float(r["ci_abs_error"]) / 0.01,
        float(r["cr_relative_error"]) / 0.10,
        float(r["ci_relative_error"]) / 0.10,
        float(r["omega_i_abs_error"]) / 0.002,
    ]

    return abs(max(values) - 1.0)

def modal_margin(r):

    values = [
        abs(float(r["p_rel_l2"]) - 0.35),
        abs(float(r["p_overlap"]) - 0.90),
        abs(float(r["dp_overlap"]) - 0.80),
    ]

    return min(values)

print("CHECKPOINT_PREFLIGHT_START", flush=True)

for atlas in ATLASES:

    for parent in sorted(
        p for a, p in registry if a == atlas
    ):

        row = registry[(atlas, parent)]

        build_model(
            {
                "atlas": atlas,
                "parent": parent,
                "checkpoint_sha256": row["checkpoint_sha256"],
            },
            global_module,
            direct_module,
        )

require(len(models) == 51, "Checkpoint preflight incomplete")

print("ALL_51_CHECKPOINTS_LOADED", flush=True)

controls = []

for atlas in ATLASES:

    for parent in sorted(
        p for a, p in registry if a == atlas
    ):

        pool = sorted(
            tid
            for tid, r in archived[atlas].items()
            if r["parent"] == parent
        )

        require(bool(pool), f"No historical targets: {atlas} {parent}")

        ids = sorted(set([
            pool[0],
            pool[-1],
            min(
                pool,
                key=lambda t: spectral_margin(archived[atlas][t])
            ),
            min(
                pool,
                key=lambda t: modal_margin(archived[atlas][t])
            ),
        ]))

        for tid in ids:

            old = archived[atlas][tid]
            new = infer(atlas, parent, tid)

            spectral_delta = max(
                abs(new["cr_pred"] - float(old["cr_pred"])),
                abs(new["ci_pred"] - float(old["ci_pred"])),
            )

            require(
                spectral_delta <= 5e-5,
                f"Spectrum reproduction failed: {atlas} {tid}"
            )

            deltas = {}

            for field in ("p_rel_l2", "p_overlap", "dp_overlap"):

                deltas[field] = abs(
                    new[field] - float(old[field])
                )

                require(
                    math.isclose(
                        new[field],
                        float(old[field]),
                        abs_tol=1e-5,
                        rel_tol=2e-5
                    ),
                    f"Modal reproduction failed: {atlas} {tid} {field}"
                )

            for field in (
                "mask_n", "s5_pass", "modal_pass", "joint_pass"
            ):

                require(
                    int(new[field]) == int(old[field]),
                    f"Classification drift: {atlas} {tid} {field}"
                )

            controls.append({
                "atlas": atlas,
                "parent": parent,
                "target_id": tid,
                "spectral_max_abs_delta": spectral_delta,
                "p_rel_l2_delta": deltas["p_rel_l2"],
                "p_overlap_delta": deltas["p_overlap"],
                "dp_overlap_delta": deltas["dp_overlap"],
                "classification_pass": 1,
            })

require(len(models) == 51, "Not all checkpoints reproduced")

print("N_CHECKPOINTS_REPRODUCED:", len(models))
print("N_CONTROL_PREDICTIONS:", len(controls))

print(
    "MAX_SPECTRAL_REPRODUCTION_DELTA:",
    max(r["spectral_max_abs_delta"] for r in controls)
)

print(
    "MAX_MODAL_REPRODUCTION_DELTA:",
    max(
        r[k]
        for r in controls
        for k in (
            "p_rel_l2_delta",
            "p_overlap_delta",
            "dp_overlap_delta"
        )
    )
)

print("ALL_HISTORICAL_REPRODUCTION_CHECKS_PASS", flush=True)

print("\n" + "=" * 72)
print("4. NEW GEOMETRIC INFERENCE")
print("=" * 72)

RUN.mkdir(exist_ok=False)

write_csv(RUN / "REPRODUCTION_CHECKS.csv", controls)

new_results = {}
start_run = time.perf_counter()

for i, item in enumerate(
    sorted(
        plan,
        key=lambda r: (
            r["atlas"],
            r["new_parent"],
            int(r["target_id"])
        )
    ),
    1
):

    atlas = item["atlas"]
    tid = int(item["target_id"])
    parent = item["new_parent"]

    route = routes[tid]
    model = registry[(atlas, parent)]

    require(parent == route["new_parent"], tid)
    require(item["old_parent"] == route["old_parent"], tid)
    require(
        item["new_checkpoint_sha256"] ==
        model["checkpoint_sha256"],
        tid
    )
    require(
        item["mode_sha256"] == refs[tid]["mode_sha256"],
        tid
    )

    pred = infer(atlas, parent, tid)

    new_results[(atlas, tid)] = pred

    if i % 100 == 0 or i == len(plan):

        elapsed = time.perf_counter() - start_run

        print(
            f"INFERENCE_PROGRESS {i}/{len(plan)} "
            f"elapsed={elapsed:.2f}s",
            flush=True
        )

require(set(new_results) == expected_keys, "Incomplete predictions")

print("ALL_NEW_INFERENCES_COMPLETE", flush=True)

print("\n" + "=" * 72)
print("5. ASSEMBLE AND COMPARE")
print("=" * 72)

summaries = {}
transition_rows = []
expert_rows = []
all_changed = []
pooled = []
pooled_old = []

def counts(rows):

    return {
        "spectral_pass": sum(int(r["s5_pass"]) for r in rows),
        "modal_pass": sum(int(r["modal_pass"]) for r in rows),
        "joint_pass": sum(int(r["joint_pass"]) for r in rows),
    }

def statistics(rows):

    result = {}

    for metric in METRICS:

        x = np.asarray(
            [float(r[metric]) for r in rows],
            dtype=float
        )

        require(np.isfinite(x).all(), metric)

        result[metric] = {
            "mean": float(np.mean(x)),
            "median": float(np.median(x)),
            "p05": float(np.quantile(x, 0.05)),
            "p95": float(np.quantile(x, 0.95)),
            "min": float(np.min(x)),
            "max": float(np.max(x)),
        }

    return result

for atlas in ATLASES:

    assembled = []
    transitions = Counter()

    for tid, route in sorted(routes.items()):

        old = archived[atlas][tid]
        row = dict(old)

        changed = int(route["changed"])
        parent = route["new_parent"]

        row["routing_changed"] = changed
        row["old_parent"] = route["old_parent"]

        row["prediction_source"] = (
            "NEW_LOCAL_INFERENCE"
            if changed
            else "HISTORICAL_UNCHANGED"
        )

        row["local_evaluation_wall_s"] = ""

        if changed:

            pred = new_results[(atlas, tid)]
            model = registry[(atlas, parent)]

            row.update(pred)

            row["parent"] = parent
            row["selected_checkpoint_name"] = model["candidate"]

            row["checkpoint_sha256"] = (
                model["checkpoint_sha256"]
            )

            row["modal_status"] = "EVALUATED"
            row["error_detail"] = ""

            # Local wall times are not historical
            # benchmark spectral/modal timings.
            row["spectral_time_s"] = ""
            row["modal_time_s"] = ""

            s5 = int(row["s5_pass"])
            s8 = int(row["modal_pass"])

            row["joint_category"] = {
                (1, 1): "JOINT_PASS",
                (1, 0): "MODAL_ONLY_FAIL",
                (0, 1): "SPECTRAL_ONLY_FAIL",
                (0, 0): "BOTH_FAIL",
            }[(s5, s8)]

            all_changed.append({
                "atlas": atlas,
                "target_id": tid,
                "Mach": row["Mach"],
                "alpha": row["alpha"],
                "old_parent": old["parent"],
                "new_parent": parent,
                "old_cr_pred": old["cr_pred"],
                "new_cr_pred": row["cr_pred"],
                "old_ci_pred": old["ci_pred"],
                "new_ci_pred": row["ci_pred"],
                "old_joint_pass": int(old["joint_pass"]),
                "new_joint_pass": int(row["joint_pass"]),
                "old_s5_pass": int(old["s5_pass"]),
                "new_s5_pass": int(row["s5_pass"]),
                "old_modal_pass": int(old["modal_pass"]),
                "new_modal_pass": int(row["modal_pass"]),
            })

        transitions[
            (
                int(old["joint_pass"]),
                int(row["joint_pass"])
            )
        ] += 1

        assembled.append(row)

    require(len(assembled) == 2000, atlas)

    old_counts = counts(list(archived[atlas].values()))
    new_counts = counts(assembled)

    require(
        tuple(old_counts.values()) == EXPECTED[atlas],
        f"Historical totals drift: {atlas}"
    )

    gained = transitions[(0, 1)]
    lost = transitions[(1, 0)]

    delta = (
        new_counts["joint_pass"]
        - old_counts["joint_pass"]
    )

    require(delta == gained - lost, "Transition mismatch")

    summaries[atlas] = {
        "historical": old_counts,
        "geometric": new_counts,
        "historical_joint_percent":
            old_counts["joint_pass"] / 20,
        "geometric_joint_percent":
            new_counts["joint_pass"] / 20,
        "delta_joint_count": delta,
        "delta_percentage_points": delta / 20,
        "common_success": transitions[(1, 1)],
        "common_failure": transitions[(0, 0)],
        "recovered": gained,
        "regressed": lost,
        "historical_errors":
            statistics(list(archived[atlas].values())),
        "geometric_errors": statistics(assembled),
    }

    for (a, b), n in sorted(transitions.items()):

        transition_rows.append({
            "atlas": atlas,
            "historical_joint_pass": a,
            "geometric_joint_pass": b,
            "n": n,
        })

    for parent in sorted(
        p for a, p in registry if a == atlas
    ):

        old_pool = [
            r for r in archived[atlas].values()
            if r["parent"] == parent
        ]

        new_pool = [
            r for r in assembled
            if r["parent"] == parent
        ]

        oc = counts(old_pool)
        nc = counts(new_pool)

        expert_rows.append({
            "atlas": atlas,
            "parent": parent,
            "old_n": len(old_pool),
            "old_s5": oc["spectral_pass"],
            "old_s8": oc["modal_pass"],
            "old_joint": oc["joint_pass"],
            "new_n": len(new_pool),
            "new_s5": nc["spectral_pass"],
            "new_s8": nc["modal_pass"],
            "new_joint": nc["joint_pass"],
            "new_joint_percent":
                100 * nc["joint_pass"] / len(new_pool)
                if new_pool else "",
        })

    write_csv(
        RUN / f"POINTWISE_GEOMETRIC_{atlas}.csv",
        assembled
    )

    pooled.extend(assembled)
    pooled_old.extend(archived[atlas].values())

    print("\nATLAS:", atlas)
    print("HISTORICAL:", old_counts)
    print("GEOMETRIC:", new_counts)
    print("RECOVERED:", gained)
    print("REGRESSED:", lost)
    print("NET_CHANGE:", delta)
    print("DELTA_PERCENTAGE_POINTS:", delta / 20)

print("\n" + "=" * 72)
print("6. POOLED RESULTS")
print("=" * 72)

require(len(pooled) == 6000, "Pooled size")
require(len(all_changed) == 2778, "Changed output size")

old_total = counts(pooled_old)
new_total = counts(pooled)

delta = new_total["joint_pass"] - old_total["joint_pass"]

summaries["POOLED"] = {
    "historical": old_total,
    "geometric": new_total,
    "historical_joint_percent":
        old_total["joint_pass"] / 60,
    "geometric_joint_percent":
        new_total["joint_pass"] / 60,
    "delta_joint_count": delta,
    "delta_percentage_points": delta / 60,
    "historical_errors": statistics(pooled_old),
    "geometric_errors": statistics(pooled),
}

print("HISTORICAL:", old_total)
print("GEOMETRIC:", new_total)
print("DELTA_PERCENTAGE_POINTS:", delta / 60)

write_csv(RUN / "JOINT_TRANSITIONS.csv", transition_rows)
write_csv(RUN / "PER_EXPERT_RESULTS.csv", expert_rows)
write_csv(RUN / "CHANGED_PREDICTIONS.csv", all_changed)

write_json(RUN / "COMPARISON_SUMMARY.json", summaries)

write_json(
    RUN / "INFERENCE_MANIFEST.json",
    {
        "status": "PASS",
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cpu_threads": 1,
        "n_models": len(models),
        "checkpoint_stage_metadata": {
            f"{atlas}/{parent}": stage
            for (atlas, parent), stage
            in checkpoint_stages.items()
        },
        "n_reproduction_controls": len(controls),
        "n_new_predictions": len(new_results),
        "n_reused_predictions": 3222,
        "geometry_manifest_sha256":
            sha(OUT / "GEOMETRY_MANIFEST.json"),
        "f04_adapter_sha256": sha(F04),
        "inference_script_sha256": sha(Path(__file__)),
        "verified_checkpoint_hashes": {
            f"{atlas}/{parent}":
                registry[(atlas, parent)]["checkpoint_sha256"]
            for atlas, parent in models
        },
        "no_training": True,
        "no_shooting": True,
        "no_optimization": True,
        "no_new_classical_calculation": True,
        "historical_outputs_modified": False,
        "timing_is_not_a_new_benchmark": True,
        "outputs": {
            p.name: sha(p)
            for p in sorted(RUN.iterdir())
            if p.is_file()
        },
    }
)

# Final verification of archived input integrity.
for path, expected in geometry_manifest["inputs"].items():
    require(
        sha(Path(path)) == expected,
        f"Final historical input drift: {path}"
    )

print("\nHISTORICAL_INPUTS_UNCHANGED")
print("OUTPUT:", RUN)
print("GEOMETRIC_INFERENCE_COMPLETE")
