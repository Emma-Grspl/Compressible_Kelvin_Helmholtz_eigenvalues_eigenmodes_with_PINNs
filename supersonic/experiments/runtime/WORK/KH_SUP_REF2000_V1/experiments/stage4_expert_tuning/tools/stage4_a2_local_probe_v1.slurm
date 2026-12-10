#!/bin/bash
#SBATCH --job-name=KH_S4_A2_P3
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
S4="$ROOT/experiments/stage4_expert_tuning"
SCRIPT="$S4/tools/compute_s4_a2_local_probe_v1.py"
ARGS=(--frozen3 "$ROOT/experiments/new_baseline_complete_frozen" --baseline "$ROOT/experiments/baseline" --classical14 "$S4/classical_AB14_v1" --out "$S4/classical_A2_criticalC00_v1")
cd "$ROOT/experiments/baseline/campaign/p1_calibration_v1/code"
python3 -B "$SCRIPT" "${ARGS[@]}" --preflight
srun python3 -B "$SCRIPT" "${ARGS[@]}" --task "$SLURM_ARRAY_TASK_ID"
