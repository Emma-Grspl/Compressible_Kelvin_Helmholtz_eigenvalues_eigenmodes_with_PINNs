#!/bin/bash
#SBATCH -A fdb@v100
#SBATCH -p gpu_p13
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --qos=qos_gpu-t3
#SBATCH --time=06:00:00
#SBATCH --array=0-8%2
#SBATCH --job-name=C50_GPU_TEST2000

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1

echo "[HOST] $(hostname)"
echo "[TASK] $SLURM_ARRAY_TASK_ID"

nvidia-smi \
    --query-gpu=name,memory.total,driver_version \
    --format=csv

srun python -B "$2/bench.py" \
    "$1" "$2" "$SLURM_ARRAY_TASK_ID" full
