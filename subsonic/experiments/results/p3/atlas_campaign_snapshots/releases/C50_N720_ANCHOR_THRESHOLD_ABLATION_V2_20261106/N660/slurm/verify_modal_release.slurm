#!/bin/bash
#SBATCH --job-name=N720MODVERIFY
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
module load pytorch-gpu/py3/2.1.1 || exit 1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
cd "$WORK/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1" || exit 2
python -B scripts/preflight.py || exit 1
python -B -m unittest discover -s tests -q || exit 1
python -B scripts/smoke_all_real_modal.py || exit 1
echo '[PASS] FULL MODAL BASELINE VERIFIED: 50/50 REAL TRAIN REFERENCES'
