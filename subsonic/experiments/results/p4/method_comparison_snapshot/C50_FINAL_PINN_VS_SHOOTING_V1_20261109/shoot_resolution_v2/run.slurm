#!/bin/bash
#SBATCH -A fdb@cpu
#SBATCH -p cpu_p1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --job-name=C50_SHOOT_RES_V2

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

PILOT_DIR="$1"
WORK_DIR="$2"

python -B "$PILOT_DIR/check_resolution.py" "$WORK_DIR"
