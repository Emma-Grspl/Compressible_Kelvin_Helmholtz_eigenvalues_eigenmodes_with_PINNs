#!/bin/bash
#SBATCH --job-name=KH_SUP_REF2000_V2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=05:00:00
#SBATCH --array=0-204%6
# Account and partition supplied by sbatch; memory options intentionally omitted.
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT="$WORK/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"
V5="$ROOT/p1_robust_reaudit_v5"
P2="$ROOT/p2_domain_scout_v1"
BLUMEN="$WORK/These_PINN_KH_RT/KH_RT_Blumen/supersonic"
OUT="$ROOT/ref2000_production_v2"
cd "$P1/code" || exit 2
export PYTHONPATH="$P1/code:${PYTHONPATH:-}"
python "$OUT/scripts/kh_sup_ref2000_production_v2.py" \
  --p1 "$P1" --v5 "$V5" --p2 "$P2" --blumen "$BLUMEN" --out "$OUT" \
  --task-index "$SLURM_ARRAY_TASK_ID"
RC=$?
echo "[REF2000] TASK=$SLURM_ARRAY_TASK_ID EXIT=$RC"
exit "$RC"
