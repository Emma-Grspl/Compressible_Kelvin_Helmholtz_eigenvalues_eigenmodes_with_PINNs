#!/bin/bash
#SBATCH --job-name=KH_CLASS_CONT
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=00:45:00

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

"$PYEXE" -B "$VALIDATOR" audit --out "$DEST"

echo "KH_CLASSICAL_CONTINUITY_JOB_COMPLETE"
