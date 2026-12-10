#!/bin/bash
#SBATCH --job-name=KH_SUP_P2_SCOUT
#SBATCH --array=0-35%6
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
# Account/partition/stdout/stderr are supplied by sbatch on the command line.

module purge
module load pytorch-gpu/py3/2.1.1

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

ROOT="$WORK/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"
V5="$ROOT/p1_robust_reaudit_v5"
P2="$ROOT/p2_domain_scout_v1"

if [ ! -f "$P2/scripts/kh_sup_p2_domain_scout_v1.py" ]; then
  echo "[ERROR] Missing P2 runner" >&2
  exit 10
fi
if ! cd "$P1/code"; then
  echo "[ERROR] Missing frozen P1 code folder" >&2
  exit 11
fi

python "$P2/scripts/kh_sup_p2_domain_scout_v1.py" \
  --p1 "$P1" --v5 "$V5" --out "$P2" \
  --task-index "$SLURM_ARRAY_TASK_ID"
RC=$?
echo "[P2] task=$SLURM_ARRAY_TASK_ID exit_status=$RC"
exit "$RC"
