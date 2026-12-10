#!/bin/bash
#SBATCH --job-name=KH_P1_V3
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --hint=nomultithread
# no --mem on Jean Zay
set -uo pipefail
ROOT="${WORK:-/lustre/fswork/projects/rech/fdb/usv13rn}/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"
V3="$ROOT/p1_calibration_v3"
module purge
module load pytorch-gpu/py3/2.1.1
rc=$?
if [ "$rc" -ne 0 ]; then echo "[ERROR] module load, rc=$rc" >&2; exit "$rc"; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$P1/code"
cd "$P1/code" || { echo "[ERROR] missing snapshot" >&2; exit 4; }
python "$V3/scripts/kh_sup_p1_full_reaudit_v3.py" \
 --p1 "$P1" --output-dir "$V3" \
 --task-index "${SLURM_ARRAY_TASK_ID:?}"
rc=$?
echo "[P1 V3] task=${SLURM_ARRAY_TASK_ID} exit_status=$rc"
exit "$rc"
