#!/bin/bash
#SBATCH -A fdb@cpu
#SBATCH -p cpu_p1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-8%3
#SBATCH --time=06:00:00
#SBATCH --job-name=C50_PINN_TEST_LAT

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

WORK_DIR="$1"
OUTPUT_DIR="$2"
MODE="$3"

python -B "$OUTPUT_DIR/bench.py" \
    "$WORK_DIR" \
    "$OUTPUT_DIR" \
    "$SLURM_ARRAY_TASK_ID" \
    "$MODE"
