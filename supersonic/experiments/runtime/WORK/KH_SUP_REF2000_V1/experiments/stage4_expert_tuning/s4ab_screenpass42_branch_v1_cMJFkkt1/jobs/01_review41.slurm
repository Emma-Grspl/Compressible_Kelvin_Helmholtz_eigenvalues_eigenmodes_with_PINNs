#!/bin/bash
#SBATCH --job-name=S4AB42_CLS
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=12:00:00
#SBATCH --array=0-40%4
#SBATCH --output=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_screenpass42_branch_v1_cMJFkkt1/logs/review_%A_%a.out
#SBATCH --error=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_screenpass42_branch_v1_cMJFkkt1/logs/review_%A_%a.err
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_screenpass42_branch_v1_cMJFkkt1/code/s4ab_review_screenpass42_v1.py' --stage one --index "$SLURM_ARRAY_TASK_ID" --work '/lustre/fswork/projects/rech/fdb/usv13rn' --out '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_screenpass42_branch_v1_cMJFkkt1'
