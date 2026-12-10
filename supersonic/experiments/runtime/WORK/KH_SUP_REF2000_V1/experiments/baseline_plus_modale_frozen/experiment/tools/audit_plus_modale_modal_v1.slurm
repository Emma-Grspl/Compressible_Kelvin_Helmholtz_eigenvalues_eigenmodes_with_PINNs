#!/bin/bash
#SBATCH --job-name=KH_N76_PM_AUD
#SBATCH --time=03:00:00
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
BASE="$ROOT/experiments/baseline"
CHARTS=(C00 C01 C02 C10 C11 C12 C20 C21 C22 C30 C31 C32)
CHART="${CHARTS[$SLURM_ARRAY_TASK_ID]}"
export PYTHONPATH="$DATA/code:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$DATA/code" || exit 2
srun python -B "$KIT/tools/audit_baseline_plus_modale_n76_v1.py" \
  --repo "$DATA/code" --atlas "$DATA" --recon "$DATA/assets" \
  --out "$KIT/audits/modal_n76" --cpus 4 --chart "$CHART"
