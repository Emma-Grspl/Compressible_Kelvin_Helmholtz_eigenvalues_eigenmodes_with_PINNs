#!/bin/bash
#SBATCH --job-name=KH_N76_SPEC_AUDIT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00

module purge
module load pytorch-gpu/py3/2.1.1

ROOT="$WORK/KH_SUP_REF2000_V1"
REPO="$WORK/These_PINN_KH_RT"
KIT="$ROOT/atlas_n76_ref2000_spectral_audit_v1"
ATLAS="$ROOT/atlas_n76_fullc_refresh_v2/payload"
BANK="$ROOT/ref2000_branch_audit_v1/results"
OUT="$KIT/results"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4

cd "$REPO" || exit 1
python -B "$KIT/scripts/kh_sup_atlas_n76_ref2000_spectral_audit_v1.py" \
  --repo "$REPO" \
  --atlas "$ATLAS" \
  --bank "$BANK" \
  --out "$OUT" \
  --device cpu
