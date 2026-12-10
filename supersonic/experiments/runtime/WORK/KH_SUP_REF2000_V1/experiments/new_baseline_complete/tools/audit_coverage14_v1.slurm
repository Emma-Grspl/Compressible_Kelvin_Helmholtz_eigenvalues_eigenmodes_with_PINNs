#!/bin/bash
#SBATCH --job-name=KH_N85_cov14
#SBATCH --time=02:00:00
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
FROZEN="$ROOT/experiments/baseline_plus_modale_frozen"
DATA="$KIT/payload"
export PYTHONPATH="$DATA/code:${PYTHONPATH:-}"
python -B "$KIT/tools/audit_coverage14_v1.py" --payload "$DATA" --frozen "$FROZEN" --out "$KIT/audits/ref2000_coverage14_v1"
