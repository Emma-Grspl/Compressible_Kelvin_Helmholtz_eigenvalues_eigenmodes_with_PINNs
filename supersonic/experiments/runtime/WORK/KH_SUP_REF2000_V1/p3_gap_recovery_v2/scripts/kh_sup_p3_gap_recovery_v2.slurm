#!/bin/bash
#SBATCH --job-name=KH_P3_BRIDGE_V2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
# Account, partition, array, log paths provided at sbatch call (Jean Zay cpu_p1).
module purge
module load pytorch-gpu/py3/2.1.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ROOT="$WORK/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"
V5="$ROOT/p1_robust_reaudit_v5"
P2="$ROOT/p2_domain_scout_v1"
P3="$ROOT/p3_branch_modal_qual_v1"
V2="$ROOT/p3_gap_recovery_v2"
if ! cd "$P1/code"; then
  echo "[ERROR] Cannot enter P1 frozen code directory" >&2
  exit 11
fi
python "$V2/scripts/kh_sup_p3_gap_recovery_v2.py" \
  --p1 "$P1" --v5 "$V5" --p2 "$P2" --p3 "$P3" --out "$V2" \
  --task-index "$SLURM_ARRAY_TASK_ID"
RC=$?
echo "[V2] task=$SLURM_ARRAY_TASK_ID rc=$RC"
exit "$RC"
