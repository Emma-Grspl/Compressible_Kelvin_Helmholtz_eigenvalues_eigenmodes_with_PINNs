#!/bin/bash
#SBATCH --job-name=KH_N160_CLASSICAL
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
cd "${WORK:?Missing WORK}/KH_SUP_REF2000_V1"
srun --ntasks=1 python3 -B "$HOME/kh_sup_n160_joint_v5.py" --stage classical \
 --out "/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_N160_REPLACEMENT_V3_20261129" --task-index "${SLURM_ARRAY_TASK_ID:?Missing task ID}"
