#!/bin/bash
#SBATCH --job-name=N720_TRAIN_SUMMARY
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00

module load pytorch-gpu/py3/2.1.1 || exit 1

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2

BASE="$WORK/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"
ROOT="$BASE/runs/C50_N720_SPECTRAL_MODAL_FULL_01"

python -B \
    "$ROOT/analysis_jobs/train720_routed_aggregate_v1.py" \
    "$BASE" || exit 1

echo "[PASS] TRAIN 720 ROUTED AUDIT"
