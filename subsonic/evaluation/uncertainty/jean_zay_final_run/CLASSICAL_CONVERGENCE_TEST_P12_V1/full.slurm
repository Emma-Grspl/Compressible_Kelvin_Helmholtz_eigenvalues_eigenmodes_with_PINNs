#!/bin/bash
#SBATCH --job-name=KH_CLASSIC_REF
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=08:00:00
#SBATCH --array=0-20%4

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

"$PYEXE" -B "$VALIDATOR" chunk \
  --dest "$DEST" \
  --index "$SLURM_ARRAY_TASK_ID"
