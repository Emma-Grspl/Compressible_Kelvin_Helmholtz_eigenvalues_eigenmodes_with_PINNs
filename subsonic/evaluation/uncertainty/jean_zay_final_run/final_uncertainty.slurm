#!/bin/bash
#SBATCH --job-name=KH_FINAL_UNCERT
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

"$PYEXE" -B "$VALIDATOR" compute --out "$DEST"

echo "KH_FINAL_UNCERTAINTY_COMPLETE"
