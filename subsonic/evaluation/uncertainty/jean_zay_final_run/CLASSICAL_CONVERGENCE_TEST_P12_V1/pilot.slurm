#!/bin/bash
#SBATCH --job-name=KH_CLASSIC_PILOT
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

"$PYEXE" -B "$VALIDATOR" pilot --dest "$DEST"

echo "CLASSICAL_PILOT_COMPLETE"
