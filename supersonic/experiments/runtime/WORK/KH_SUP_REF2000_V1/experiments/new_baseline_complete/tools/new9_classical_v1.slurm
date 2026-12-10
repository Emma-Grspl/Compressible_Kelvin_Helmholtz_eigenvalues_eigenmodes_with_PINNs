#!/bin/bash
#SBATCH --job-name=KH_N85_classical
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
KIT="$ROOT/experiments/new_baseline_complete"
GEOMETRY="$KIT/geometry_v1"
NEW="$KIT/classical_new9_v1"
cd "$BASE/campaign/p1_calibration_v1/code"
python -B "$KIT/tools/compute_new9_v1.py" --geometry "$GEOMETRY" --baseline "$BASE" --out "$NEW" --preflight
srun python -B "$KIT/tools/compute_new9_v1.py" --geometry "$GEOMETRY" --baseline "$BASE" --out "$NEW" --task "$SLURM_ARRAY_TASK_ID"
