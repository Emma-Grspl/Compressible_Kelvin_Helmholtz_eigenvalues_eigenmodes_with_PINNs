#!/bin/bash
#SBATCH --job-name=KH_N85_grad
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
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT="$WORK/KH_SUP_REF2000_V1"
KIT="$ROOT/experiments/new_baseline_complete"
DATA="$KIT/payload"
export PYTHONPATH="$DATA/code:${PYTHONPATH:-}"
cd "$DATA/code"
python -B "$KIT/tools/check_new2_gradients_v2.py" --payload "$DATA"
