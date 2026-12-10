#!/bin/bash
#SBATCH -A fdb@cpu
#SBATCH -p cpu_p1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:45:00
#SBATCH --array=0-11%6
#SBATCH --job-name=C50_MODAL_V3

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

python -B "$2/rescore.py" \
    "$1" "$2" "$3" "$SLURM_ARRAY_TASK_ID"
