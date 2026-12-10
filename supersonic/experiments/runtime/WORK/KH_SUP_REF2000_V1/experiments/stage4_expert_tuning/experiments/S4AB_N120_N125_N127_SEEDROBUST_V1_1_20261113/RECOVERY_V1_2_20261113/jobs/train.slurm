#!/bin/bash
#SBATCH --job-name=KH_SR_TR
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=16:00:00
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4AB_N120_N125_N127_SEEDROBUST_V1_1_20261113/RECOVERY_V1_2_20261113/seedrobust_dispatch_v1_2.py' train --index "$SLURM_ARRAY_TASK_ID"
