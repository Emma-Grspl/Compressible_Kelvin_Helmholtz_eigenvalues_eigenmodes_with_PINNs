#!/bin/bash
#SBATCH --job-name=KH_N76_PM_SPEC
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --account=fdb@cpu
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
ROOT="$WORK/KH_SUP_REF2000_V1"
KIT="$ROOT/experiments/baseline_plus_modale"
DATA="$KIT/payload"
BASE="$ROOT/experiments/baseline"
export PYTHONPATH="$DATA/code:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$DATA/code" || exit 2
srun python -B "$KIT/tools/audit_plus_modale_ref2000_spectral_v1.py" \
  --repo "$DATA/code" --atlas "$DATA" \
  --bank "$BASE/campaign/ref2000_branch_audit_v1/results" \
  --out "$KIT/audits/ref2000_spectral" --device cpu
