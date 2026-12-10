#!/bin/bash
#SBATCH --job-name=KH_N76_PM_GRAD
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --account=fdb@cpu
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
ROOT="$WORK/KH_SUP_REF2000_V1"
KIT="$ROOT/experiments/baseline_plus_modale"
DATA="$KIT/payload"
export PYTHONPATH="$DATA/code:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
cd "$DATA/code" || exit 2
srun python -B "$KIT/tools/check_modal_gradients_v1.py" --payload "$DATA" --baseline "$ROOT/experiments/baseline" --chart C00
