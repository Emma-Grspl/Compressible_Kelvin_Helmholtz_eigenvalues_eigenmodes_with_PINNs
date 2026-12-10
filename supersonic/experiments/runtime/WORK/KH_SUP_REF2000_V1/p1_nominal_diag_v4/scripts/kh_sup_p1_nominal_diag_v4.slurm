#!/bin/bash
#SBATCH --job-name=KH_P1_V4N
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --hint=nomultithread
# IDRIS Jean Zay: no --mem flags
set -uo pipefail
ROOT="${WORK:-/lustre/fswork/projects/rech/fdb/usv13rn}/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"
V3="$ROOT/p1_calibration_v3"
V4="$ROOT/p1_nominal_diag_v4"
module purge
module load pytorch-gpu/py3/2.1.1
rc=$?
if [ "$rc" -ne 0 ]; then echo "[ERROR] module load rc=$rc" >&2; exit "$rc"; fi
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$P1/code"
cd "$P1/code" || { echo "[ERROR] Missing P1 frozen copy" >&2; exit 4; }
TASK=$((SLURM_ARRAY_TASK_ID + 1))
python "$V4/scripts/kh_sup_p1_nominal_diag_v4.py" \
  --p1 "$P1" --v3 "$V3" --output-dir "$V4" --task-index "$TASK"
rc=$?
echo "[P1 V4] task=$TASK rc=$rc"
exit "$rc"
