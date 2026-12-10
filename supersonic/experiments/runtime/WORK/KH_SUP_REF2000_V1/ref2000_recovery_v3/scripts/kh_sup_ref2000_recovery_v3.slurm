#!/bin/bash
#SBATCH --job-name=KH_REF2000_RECOV_V3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --array=0-21%4
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT="$WORK/KH_SUP_REF2000_V1"
REF="$ROOT/ref2000_production_v2"
OUT="$ROOT/ref2000_recovery_v3"
P1="$ROOT/p1_calibration_v1"
cd "$P1/code" || exit 2
export PYTHONPATH="$P1/code:${PYTHONPATH:-}"
python "$OUT/scripts/kh_sup_ref2000_recovery_v3.py" \
  --ref "$REF" --p1 "$P1" --v5 "$ROOT/p1_robust_reaudit_v5" \
  --p2 "$ROOT/p2_domain_scout_v1" \
  --blumen "$WORK/These_PINN_KH_RT/KH_RT_Blumen/supersonic" \
  --out "$OUT" --task-index "$SLURM_ARRAY_TASK_ID"
rc=$?
echo "[V3] TASK=$SLURM_ARRAY_TASK_ID EXIT=$rc"
exit "$rc"
