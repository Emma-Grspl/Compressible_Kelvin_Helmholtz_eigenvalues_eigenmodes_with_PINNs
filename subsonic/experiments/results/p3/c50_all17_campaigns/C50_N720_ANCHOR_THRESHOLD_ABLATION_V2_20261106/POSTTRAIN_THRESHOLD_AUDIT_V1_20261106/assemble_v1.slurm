#!/bin/bash
#SBATCH --job-name=C50T_ATLAS
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BUDGETS=(660 670 680 690 700 710)
N="${BUDGETS[$SLURM_ARRAY_TASK_ID]}"
BASE="$WORK/C50_N720_ANCHOR_THRESHOLD_ABLATION_V2_20261106/N$N"
CAMPAIGN="C50_N${N}_ANCHOR_THRESHOLD_V2"
RUN="$BASE/runs/$CAMPAIGN"
cd "$BASE"
export BASELINE_DIR="$PWD"
python -B scripts/preflight.py
python -B scripts/assemble_atlas.py --campaign "$CAMPAIGN"
test -s "$RUN/atlas/ATLAS.json"
echo "[PASS] N$N atlas"
