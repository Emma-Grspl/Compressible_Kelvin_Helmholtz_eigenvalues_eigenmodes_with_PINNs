#!/bin/bash
#SBATCH --job-name=KH_P1_FIX_V2
#SBATCH --array=0-2
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread

# IMPORTANT: run via sbatch --account=fdb@cpu --partition=cpu_p1 --output=... --error=...
# This job does not modify frozen P1 sources or their original audit results.
set -uo pipefail
ROOT="${WORK:-/lustre/fswork/projects/rech/fdb/usv13rn}/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"
V2="$ROOT/p1_targeted_repair_v2"

module purge
module load pytorch-gpu/py3/2.1.1
RC=$?
if [ "$RC" -ne 0 ]; then
  echo "[ERROR] Cannot load scientific Python module, rc=$RC" >&2
  exit "$RC"
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="$P1/code"
cd "$P1/code" || { echo "[ERROR] Missing P1 frozen code" >&2; exit 4; }
python "$V2/scripts/kh_sup_p1_targeted_repair_v2.py" \
  --p1 "$P1" \
  --output-dir "$V2/results" \
  --task-index "${SLURM_ARRAY_TASK_ID:?missing array id}"
RC=$?
echo "[P1 V2] task=${SLURM_ARRAY_TASK_ID} exit_status=$RC"
exit "$RC"
