#!/bin/bash
#SBATCH -A fdb@cpu
#SBATCH -p cpu_p1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --job-name=C50_PINN_SEEDED

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

python -B "$2/run_test.py" \
    "$1" "$2" "$SLURM_ARRAY_TASK_ID"
