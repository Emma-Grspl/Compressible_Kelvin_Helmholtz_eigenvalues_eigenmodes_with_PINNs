#!/bin/bash
#SBATCH -A fdb@cpu
#SBATCH -p cpu_p1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --job-name=C50_PINN_LAT_V2
#SBATCH --array=1,2,4

export OMP_NUM_THREADS="$SLURM_ARRAY_TASK_ID"
export MKL_NUM_THREADS="$SLURM_ARRAY_TASK_ID"
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

WORK_DIR="$1"
SCRIPT_DIR="$WORK_DIR/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/pilot_latency_threads_v1"

echo "========== ENVIRONNEMENT =========="
echo "Host: $(hostname)"
echo "Threads: $SLURM_ARRAY_TASK_ID"
echo "WORK: $WORK_DIR"
echo "Script: $SCRIPT_DIR/bench.py"

if [ ! -f "$SCRIPT_DIR/bench.py" ]; then
    echo "[ERROR] bench.py introuvable"
    exit 1
fi

python -B "$SCRIPT_DIR/bench.py" \
    "$WORK_DIR" "$SLURM_ARRAY_TASK_ID"
