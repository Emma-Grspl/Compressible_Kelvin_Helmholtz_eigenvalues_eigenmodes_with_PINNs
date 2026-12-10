import os
import sys
import csv
import json
import time
from pathlib import Path

import numpy as np

work = Path(sys.argv[1]).resolve(strict=True)
nthreads = int(sys.argv[2])

# Configuration AVANT l'import des modules scientifiques.
os.environ["OMP_NUM_THREADS"] = str(nthreads)
os.environ["MKL_NUM_THREADS"] = str(nthreads)
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch

torch.set_num_threads(nthreads)
torch.set_num_interop_threads(1)

release = work / "C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"
campaign = "C50_N720_SPECTRAL_MODAL_FULL_01"
run = release / "runs" / campaign

os.environ["BASELINE_DIR"] = str(release)

sys.path.insert(0, str(release))
sys.path.insert(0, str(release / "scripts"))

from common import get_config
from train_stage import safe_stage_load, modules
from evaluation_core import predictor

pid = "T2000_0000"
refdir = run / "sealed_references/sealed_test2000_v1/labels"

meta = json.loads((refdir / f"{pid}.json").read_text())

with np.load(refdir / f"{pid}.npz", allow_pickle=False) as z:
    y = z["y"].copy()

with (run / "final_evaluation/SEALED_RESULTS.csv").open(newline="") as f:
    row = next(
        r for r in csv.DictReader(f)
        if r["test_id"] == pid
    )

chart = row["chart"]
alpha = float(meta["alpha"])
mach = float(meta["Mach"])
ci_frozen = float(row["ci_pred"])

print("========== CONFIGURATION ==========", flush=True)
print("Host:", os.uname().nodename, flush=True)
print("Threads PyTorch:", torch.get_num_threads(), flush=True)
print("Point:", pid, flush=True)
print("Chart:", chart, flush=True)
print("Grid:", len(y), flush=True)

# Prédicteur complet : implémentation scientifique figée.
t0 = time.perf_counter()
full_predictor = predictor(campaign, chart, device="cpu")
print("Chargement complet (s):", time.perf_counter()-t0, flush=True)

# Réseau spectral seul : mêmes poids et architecture figés.
value, receipt = safe_stage_load(
    campaign, chart, "joint", "cpu"
)

cfg = get_config(chart)
_, joint_module = modules(cfg["family"])
jcfg = cfg["joint"]

ci_net = joint_module.CiAtlasNet(
    **cfg["domain"],
    ci_init=1.,
    width=jcfg["ci_width"],
    depth=jcfg["ci_depth"],
).to(device="cpu", dtype=torch.float64)

ci_net.load_state_dict(
    value["ci_state_dict"],
    strict=True
)
ci_net.eval()

def spectral():
    a = torch.tensor([[alpha]], dtype=torch.float64)
    m = torch.tensor([[mach]], dtype=torch.float64)
    with torch.inference_mode():
        return float(ci_net(a, m).item())

def full():
    return full_predictor(y, mach, alpha)

assert abs(spectral() - ci_frozen) < 1e-10
assert abs(full()[2] - ci_frozen) < 1e-10

def measure(name, func):
    for _ in range(5):
        func()

    times = []

    for _ in range(50):
        start = time.perf_counter_ns()
        func()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        times.append(elapsed)

    values = np.asarray(times)

    print(f"\n========== {name} ==========", flush=True)
    print("n =", len(values), flush=True)
    print("mean_ms =", float(np.mean(values)), flush=True)
    print("p50_ms =", float(np.percentile(values, 50)), flush=True)
    print("p95_ms =", float(np.percentile(values, 95)), flush=True)
    print("min_ms =", float(np.min(values)), flush=True)
    print("max_ms =", float(np.max(values)), flush=True)

measure("PINN_SPECTRAL", spectral)
measure("PINN_FULL_4920_POINTS", full)

print("\n[PASS] Benchmark threads terminé", flush=True)
