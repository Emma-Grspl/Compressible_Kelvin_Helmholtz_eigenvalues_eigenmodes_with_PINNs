#!/bin/bash
#SBATCH --job-name=KH4M_RUN
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --array=0-479%4
#SBATCH --chdir=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4AB_FINAL_4METHODS_REF2000_V1_1_20261116
#SBATCH --output=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4AB_FINAL_4METHODS_REF2000_V1_1_20261116/logs/worker_%A_%a.out
#SBATCH --error=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4AB_FINAL_4METHODS_REF2000_V1_1_20261116/logs/worker_%A_%a.err
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4AB_FINAL_4METHODS_REF2000_V1_1_20261116/code/s4ab_final_4methods_v1_1.py' worker --index "$SLURM_ARRAY_TASK_ID"
