#!/bin/bash
#SBATCH --job-name=KH_S4_AB14_P3
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT="$WORK/KH_SUP_REF2000_V1"
BASE="$ROOT/experiments/baseline"
S4="$ROOT/experiments/stage4_expert_tuning"
FROZEN3="$ROOT/experiments/new_baseline_complete_frozen"
TARGETS="$S4/audits/stage4_AB_targets_v1"
NEW="$S4/classical_AB14_v1"
PY="$S4/tools/compute_stage4_ab14_v1.py"
cd "$BASE/campaign/p1_calibration_v1/code"
python -B "$PY" --frozen3 "$FROZEN3" --proposals "$TARGETS" --baseline "$BASE" --out "$NEW" --preflight
srun python -B "$PY" --frozen3 "$FROZEN3" --proposals "$TARGETS" --baseline "$BASE" --out "$NEW" --task "$SLURM_ARRAY_TASK_ID"
