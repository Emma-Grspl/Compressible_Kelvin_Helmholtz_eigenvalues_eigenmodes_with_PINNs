#!/bin/bash
#SBATCH --job-name=C01ID23_CLS
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=08:00:00
#SBATCH --array=2-3%2
#SBATCH --output=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_ID23_REVERIFY_V2_6278fk0k/logs/anchor_%A_%a.out
#SBATCH --error=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_ID23_REVERIFY_V2_6278fk0k/logs/anchor_%A_%a.err
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_ID23_REVERIFY_V2_6278fk0k/code/c01_local12_id2_id3_reverify_v2.py' --work '/lustre/fswork/projects/rech/fdb/usv13rn' --base '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4_AB_ANCHOR_DENSITY_V1/payload' --geometry '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_GEOMETRY_V1_9nTgUfvw' --modal115 '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C00_TARGET8_ID4_LOCAL_REVERIFY_V2_f9zAdT3F/04_MODAL_REFERENCE_INDEX_115_VERIFIED_V2.csv' --original '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_CLASSICAL_V1_AbPaFylz' --out '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_ID23_REVERIFY_V2_6278fk0k' --stage one --index "$SLURM_ARRAY_TASK_ID"
