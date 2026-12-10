#!/bin/bash
#SBATCH --job-name=KH_SUP_P1
#SBATCH --array=0-3
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread

# This is a VERSIONED PILOT. Submit using --output and --error in the sbatch call.
# Does not use --overwrite; the historical auditor skips tasks with DONE.json.
set -uo pipefail
P1="/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/p1_calibration_v1"
if [ ! -f "$P1/code/scripts/evaluation/run_dense_supersonic_convergence_audit.py" ]; then
  echo "[ERROR] P1 scientific snapshot missing: $P1" >&2
  exit 2
fi

module purge
module load pytorch-gpu/py3/2.1.1
mod_rc=$?
if [ "$mod_rc" -ne 0 ]; then
  echo "[ERROR] Cannot load audited scientific Python stack; rc=$mod_rc" >&2
  exit "$mod_rc"
fi

export PYTHONPATH="$P1/code:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -c 'import numpy,pandas,scipy,matplotlib; print("NUMERICAL STACK OK")'
if [ "$?" -ne 0 ]; then
  echo '[ERROR] Scientific packages not available.' >&2
  exit 3
fi

cd "$P1/code" || { echo "[ERROR] Cannot enter P1/code" >&2; exit 4; }
python -m scripts.evaluation.run_dense_supersonic_convergence_audit \
  --repo "$P1" \
  --output-dir "$P1/audit" \
  --task-index "${SLURM_ARRAY_TASK_ID:?missing array index}"
rc=$?
echo "[P1] index=$SLURM_ARRAY_TASK_ID exit_status=$rc"
exit "$rc"
