#!/bin/bash
#SBATCH --job-name=KH_P0_CONVERGENCE
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

python3 -B - <<'PY'
import os
import json
import math
import subprocess
import sys
from pathlib import Path

W = Path(os.environ["WORK"])
out = Path(os.environ["P0_PILOT_DIR"])

solver = W / (
    "These_PINN_KH_RT/scripts/"
    "check_subsonic_classical_box_resolution_convergence.py"
)
assert solver.is_file()

datasets = {
    "TRAIN_WORST": W / "KH_C50_N720_DATASETS_v1/TRAIN/classical/TRAIN_720",
    "TEST_WORST": W / "KH_C50_N720_DATASETS_v1/TEST/classical/SEALED_TEST_2000",
}

for label, folder in datasets.items():
    candidates = []

    for path in folder.glob("*.json"):
        d = json.loads(path.read_text())
        delta = float(d["ci_solver_difference"])

        if math.isfinite(delta):
            candidates.append((delta, d))

    assert candidates, label

    delta, d = max(candidates, key=lambda item: item[0])

    M = float(d["Mach"])
    alpha = float(d["alpha"])
    eta = float(d["eta"])
    ci = float(d["ci_modal_solver"])

    assert abs(alpha - eta * math.sqrt(1 - M*M)) < 1e-9
    assert ci > 0

    # Dépasser le domaine utilisé par le producteur classique.
    L0 = max(20, math.ceil(abs(float(d["mode_y_max"]))) + 5)
    L1 = L0 + 10

    # Résolution approximative 0,06 puis 0,03.
    N0 = math.ceil(2 * L1 / 0.06) + 1
    N1 = 2 * N0 - 1

    target = out / label
    assert not target.exists(), target

    print(
        "\nCASE", label,
        "point_id", d["point_id"],
        "Mach", M,
        "eta", eta,
        "alpha", alpha,
        "ci_modal", ci,
        "ci_robust", d["ci_robust_shooting"],
        "recorded_delta", delta,
        "L", (L0, L1),
        "N", (N0, N1),
        flush=True
    )

    command = [
        sys.executable, "-B", str(solver),
        "--alpha", str(alpha),
        "--Mach", str(M),
        "--cr0", "0",
        "--ci0", str(ci),
        "--L-list", f"{L0},{L1}",
        "--N-list", f"{N0},{N1}",
        "--outdir", str(target),
    ]

    subprocess.run(command, check=True)

print("\nP0_CONVERGENCE_PILOT_COMPLETED")
PY
