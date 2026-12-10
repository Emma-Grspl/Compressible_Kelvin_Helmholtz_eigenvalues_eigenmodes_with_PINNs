import csv
import gc
import inspect
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

work = Path(sys.argv[1]).resolve(strict=True)
out = Path(sys.argv[2]).resolve(strict=True)
index = int(sys.argv[3])
mode = sys.argv[4]

assert mode in ("pilot", "full")
assert 0 <= index < 9

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

assert torch.cuda.is_available(), "CUDA not available"
assert torch.cuda.device_count() == 1, (
    "Expected exactly one allocated GPU"
)

gpu_name = torch.cuda.get_device_name(0)

print(
    "[GPU]",
    gpu_name,
    "CUDA_VISIBLE_DEVICES=",
    os.environ.get("CUDA_VISIBLE_DEVICES"),
    "torch=", torch.__version__,
    "torch_cuda=", torch.version.cuda,
    flush=True
)

jobs = [
    (n, seed)
    for n in (680, 720, 800)
    for seed in (1234, 2345, 3456)
]

n, seed = jobs[index]

if seed == 1234:
    if n == 680:
        base = work / "C50_N720_ANCHOR_THRESHOLD_ABLATION_V2_20261106/N680"
        campaign = "C50_N680_ANCHOR_THRESHOLD_V2"
    elif n == 720:
        base = work / "C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"
        campaign = "C50_N720_SPECTRAL_MODAL_FULL_01"
    else:
        base = work / "C50_N720_ANCHOR_BUDGET_ABLATION_V1/N800"
        campaign = "C50_N800_ANCHOR_BUDGET_V1"
else:
    base = (
        work / "C50_N680_N720_N800_SEED_REPRO_V1_20261107"
        / f"N{n}" / f"seed_{seed}"
    )
    campaign = f"C50_N{n}_SEED{seed}_REPRO_V1"

run = base / "runs" / campaign
identifier = f"N{n}_s{seed}"

final = out / f"{mode}_{identifier}.csv"
partial = out / f"{mode}_{identifier}.csv.partial"

if final.exists() or partial.exists():
    raise RuntimeError("Existing result; refusing overwrite")

os.environ["WORK"] = str(work)
sys.path.insert(0, str(base / "scripts"))
sys.path.insert(0, str(base))

from common import BASE, sha
from evaluation_core import predictor, route

assert Path(BASE).resolve() == base.resolve()

atlas_path = run / "atlas/ATLAS.json"
summary_path = run / "final_evaluation/SUMMARY.json"
results_path = run / "final_evaluation/SEALED_RESULTS.csv"

refdir = (
    run / "sealed_references"
    / "sealed_test2000_v1"
)

expected_manifest_sha = (
    "99469ae5cbd89fc223769599585b647f7a1882ce22221e76ccd0bfba5b704683"
)

assert sha(refdir / "ACCEPTED_LABELS.json") == expected_manifest_sha

atlas = json.loads(atlas_path.read_text())
summary = json.loads(summary_path.read_text())

expected = {
    (680, 1234): 1984,
    (680, 2345): 1984,
    (680, 3456): 1984,
    (720, 1234): 1984,
    (720, 2345): 1987,
    (720, 3456): 1988,
    (800, 1234): 1991,
    (800, 2345): 1989,
    (800, 3456): 1987,
}

assert summary["status"] == "COMPLETE"
assert summary["n_total"] == 2000
assert summary["passes"] == expected[(n, seed)]
assert summary["execution_errors"] == 0
assert sha(atlas_path) == summary["atlas_sha256"]
assert len(atlas["models"]) == 50

with results_path.open(newline="") as f:
    records = list(csv.DictReader(f))

assert len(records) == 2000
assert len({r["test_id"] for r in records}) == 2000
assert all(r["success"].lower() == "true" for r in records)

if mode == "pilot":
    records = [
        r for r in records
        if r["test_id"] == "T2000_0000"
    ]

repeats = 50 if mode == "pilot" else 3

by_chart = defaultdict(list)
for row in records:
    by_chart[row["chart"]].append(row)

columns = [
    "budget", "seed", "test_id", "chart",
    "Mach", "eta", "alpha", "n_y",
    "repeat",
    "route_spectral_ms", "route_full_ms",
    "spectral_ms", "full_ms",
    "ci_pinn", "ci_frozen",
    "atlas_sha256", "hostname",
    "gpu_name", "cuda_visible_devices"
]

print(
    f"[START] {identifier} {mode}: "
    f"{len(records)} points, {repeats} repetitions",
    flush=True
)

count = 0

with partial.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()

    for chart in sorted(by_chart):
        start_load = time.perf_counter()

        # Le prédicteur officiel vérifie les checkpoints et leur provenance.
        predict = predictor(
            campaign, chart, device="cuda"
        )

        load_seconds = time.perf_counter() - start_load

        # Récupère le réseau spectral déjà chargé par le prédicteur figé.
        ci_net = inspect.getclosurevars(
            predict
        ).nonlocals.get("ci")

        assert ci_net is not None
        assert not ci_net.training

        group = by_chart[chart]

        for row in group:
            pid = row["test_id"]

            npz = refdir / "labels" / f"{pid}.npz"

            with np.load(npz, allow_pickle=False) as z:
                y = z["y"].copy()
                mach = float(z["Mach"])
                eta = float(z["eta"])
                alpha = float(z["alpha"])
                assert str(z["test_id"].item()) == pid

            assert y.ndim == 1 and len(y) >= 2
            assert np.isfinite(y).all()
            assert np.all(np.diff(y) > 0)
            assert abs(mach - float(row["Mach"])) <= 1e-12
            assert abs(eta - float(row["eta"])) <= 1e-12

            assert route(
                atlas["models"], mach, eta
            )["chart"] == chart

            ci_expected = float(row["ci_pred"])
            assert math.isfinite(ci_expected)

            def spectral():
                a = torch.tensor(
                    [[alpha]], dtype=torch.float64, device="cuda"
                )
                m = torch.tensor(
                    [[mach]], dtype=torch.float64, device="cuda"
                )

                with torch.inference_mode():
                    return float(ci_net(a, m).item())

            def full():
                return predict(y, mach, alpha)

            if row is group[0]:
                for _ in range(5):
                    spectral()
                    full()

            assert abs(spectral() - ci_expected) < 1e-10

            p, q, ci = full()

            assert abs(ci - ci_expected) < 1e-10
            assert p.shape == q.shape == y.shape
            assert np.isfinite(p).all()
            assert np.isfinite(q).all()

            for rep in range(repeats):
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                route(atlas["models"], mach, eta)
                t1 = time.perf_counter_ns()

                ci_s = spectral()
                torch.cuda.synchronize()
                t2 = time.perf_counter_ns()

                route(atlas["models"], mach, eta)
                t3 = time.perf_counter_ns()

                pp, qq, ci_f = full()
                torch.cuda.synchronize()
                t4 = time.perf_counter_ns()

                assert abs(ci_s - ci_expected) < 1e-10
                assert abs(ci_f - ci_expected) < 1e-10

                writer.writerow({
                    "budget": n,
                    "seed": seed,
                    "test_id": pid,
                    "chart": chart,
                    "Mach": mach,
                    "eta": eta,
                    "alpha": alpha,
                    "n_y": len(y),
                    "repeat": rep,
                    "route_spectral_ms": (t1-t0)/1e6,
                    "route_full_ms": (t3-t2)/1e6,
                    "spectral_ms": (t2-t0)/1e6,
                    "full_ms": (t4-t2)/1e6,
                    "ci_pinn": ci_f,
                    "ci_frozen": ci_expected,
                    "atlas_sha256": summary["atlas_sha256"],
                    "hostname": os.uname().nodename,
                    "gpu_name": gpu_name,
                    "cuda_visible_devices": os.environ.get(
                        "CUDA_VISIBLE_DEVICES", ""
                    )
                })

                count += 1

        f.flush()

        print(
            f"[CHART] {identifier}: {chart}, "
            f"{len(group)} points, "
            f"load={load_seconds:.2f}s, "
            f"samples={count}",
            flush=True
        )

        del predict, ci_net
        gc.collect()

assert count == len(records) * repeats

partial.rename(final)

print(
    f"[PASS] {identifier} {mode}: "
    f"{count} timed samples, "
    f"{len(records)} points",
    flush=True
)
print("OUTPUT:", final, flush=True)
