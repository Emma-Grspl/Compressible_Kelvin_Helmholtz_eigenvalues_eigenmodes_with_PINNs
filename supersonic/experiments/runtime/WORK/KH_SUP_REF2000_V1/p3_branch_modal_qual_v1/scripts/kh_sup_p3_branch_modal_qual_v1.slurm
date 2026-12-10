#!/bin/bash
#SBATCH --job-name=KH_SUP_P3_QUAL
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
# Account, partition, array, output and error supplied by sbatch command.
module purge
module load pytorch-gpu/py3/2.1.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ROOT="$WORK/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"
V5="$ROOT/p1_robust_reaudit_v5"
P2="$ROOT/p2_domain_scout_v1"
P3="$ROOT/p3_branch_modal_qual_v1"
if ! cd "$P1/code"; then
  echo "[ERROR] Cannot enter frozen P1 code directory" >&2
  exit 11
fi
python "$P3/scripts/kh_sup_p3_branch_modal_qual_v1.py" \
  --p1 "$P1" --v5 "$V5" --p2 "$P2" --out "$P3" \
  --task-index "$SLURM_ARRAY_TASK_ID"
RC=$?
echo "[P3] task=$SLURM_ARRAY_TASK_ID exit_status=$RC"
exit "$RC"
