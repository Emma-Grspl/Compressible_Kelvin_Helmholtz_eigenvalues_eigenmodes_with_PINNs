#!/bin/bash
#SBATCH --job-name=N720_TEST_REF_REVIEW
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00

module load pytorch-gpu/py3/2.1.1 || exit 1

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2

BASE="$WORK/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"
ROOT="$BASE/runs/C50_N720_SPECTRAL_MODAL_FULL_01"

python -B \
    "$ROOT/analysis_jobs/test2000_reference_screen_v1.py" \
    --base "$BASE" \
    --campaign C50_N720_SPECTRAL_MODAL_FULL_01 \
    --snapshot sealed_test2000_v1 \
    --out "$ROOT/analysis_jobs/TEST2000_REFERENCE_REVIEW_v1" || exit 1

echo "[PASS] TEST REFERENCE SCREEN COMPLETE"
