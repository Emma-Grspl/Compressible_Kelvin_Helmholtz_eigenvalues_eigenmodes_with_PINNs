#!/bin/bash
#SBATCH --job-name=S4B_LAST244
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=08:00:00
#SBATCH --output=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_blumen_last3_v1_v1BqjlBh/logs/id244_%j.out
#SBATCH --error=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_blumen_last3_v1_v1BqjlBh/logs/id244_%j.err
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_blumen_last3_v1_v1BqjlBh/code/s4ab_last3_verify_v1.py' --work '/lustre/fswork/projects/rech/fdb/usv13rn' --out '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_blumen_last3_v1_v1BqjlBh' --stage one --id 244
