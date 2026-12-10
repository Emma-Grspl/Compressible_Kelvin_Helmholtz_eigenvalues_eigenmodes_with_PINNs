#!/bin/bash
#SBATCH --job-name=KH_P12_BEST
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4

python3 -B "$HOME/KH_SUBSONIC_FINAL_VALIDATION_V1.py" \
  best \
  --out "$KH_FINAL_RUN/p12_best"

echo "P12_BEST_VALIDATION_COMPLETE"
