#!/bin/bash
#SBATCH --job-name=KH_S4_AB_GRAD
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
ROOT="$WORK/KH_SUP_REF2000_V1"
S4="$ROOT/experiments/stage4_expert_tuning"
P="$S4/experiments/S4_AB_ANCHOR_DENSITY_V1/payload"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$P/code:${PYTHONPATH:-}"
cd "$P/code"
python -B "$S4/tools/check_stage4_gradients_v1.py" --payload "$P"
