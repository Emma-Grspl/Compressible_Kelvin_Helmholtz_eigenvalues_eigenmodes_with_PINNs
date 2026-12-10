#!/bin/bash
#SBATCH --job-name=N720_TRAIN_AUDIT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --array=0-49%8

module load pytorch-gpu/py3/2.1.1 || exit 1

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

cd "$WORK/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1" || exit 1

CHART=$(python -B - <<'PY'
import csv, os

idx = int(os.environ["SLURM_ARRAY_TASK_ID"])

with open("configs/INDEX.tsv", newline="") as f:
    rows = list(csv.DictReader(f, delimiter="\t"))

assert len(rows) == 50
assert int(rows[idx]["index"]) == idx

print(rows[idx]["chart"])
PY
) || exit 1

echo "========== TRAIN $CHART =========="

python -B scripts/diagnose_train.py \
    --campaign C50_N720_SPECTRAL_MODAL_FULL_01 \
    --chart "$CHART" || exit 1

echo "[PASS] TRAIN DIAGNOSTIC $CHART"
