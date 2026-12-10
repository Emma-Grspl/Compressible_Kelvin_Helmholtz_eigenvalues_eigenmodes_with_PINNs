#!/bin/bash
#SBATCH --job-name=S4_N130_EW
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=12:00:00
#SBATCH --array=0-39%4
#SBATCH --output=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4AB_ABLATION_N130_JOINT_REF2000_V1_20261113/logs/worker_%A_%a.out
#SBATCH --error=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4AB_ABLATION_N130_JOINT_REF2000_V1_20261113/logs/worker_%A_%a.err
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4AB_ABLATION_N130_JOINT_REF2000_V1_20261113/code/s4ab_ablation_eval_n130_v1.py' worker --index "$SLURM_ARRAY_TASK_ID"
