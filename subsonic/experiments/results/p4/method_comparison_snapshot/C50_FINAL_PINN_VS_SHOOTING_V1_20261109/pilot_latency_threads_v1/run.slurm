#!/bin/bash
#SBATCH -A fdb@cpu
#SBATCH -p cpu_p1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --job-name=C50_PINN_LAT
#SBATCH --array=1,2,4

export OMP_NUM_THREADS="$SLURM_ARRAY_TASK_ID"
export MKL_NUM_THREADS="$SLURM_ARRAY_TASK_ID"
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

python -B "$SCRIPT_DIR/bench.py" \
    "$1" "$SLURM_ARRAY_TASK_ID"
