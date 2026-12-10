#!/bin/bash
#SBATCH --job-name=S4B_BLM3
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/blumen_ref2000_196_198_S4AB_v1_3fxI3pAI/logs/classical_%j.out
#SBATCH --error=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/blumen_ref2000_196_198_S4AB_v1_3fxI3pAI/logs/classical_%j.err
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B "/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/blumen_ref2000_196_198_S4AB_v1_3fxI3pAI/code/s4ab_correct56_v1.py" --work "/lustre/fswork/projects/rech/fdb/usv13rn" --out "/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/blumen_ref2000_196_198_S4AB_v1_3fxI3pAI" --stage solve
