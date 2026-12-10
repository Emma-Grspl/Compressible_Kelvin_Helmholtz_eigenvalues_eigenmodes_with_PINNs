#!/bin/bash
#SBATCH --job-name=C50R_ATLAS
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BUDGETS=(680 720 800)
SEEDS=(2345 3456)
N="${BUDGETS[$((SLURM_ARRAY_TASK_ID / 2))]}"
SEED="${SEEDS[$((SLURM_ARRAY_TASK_ID % 2))]}"
BASE="$WORK/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N${N}/seed_${SEED}"
CAMP="C50_N${N}_SEED${SEED}_REPRO_V1"
RUN="$BASE/runs/$CAMP"
cd "$BASE"
export BASELINE_DIR="$PWD"
python -B scripts/preflight.py
python -B scripts/assemble_atlas.py --campaign "$CAMP"
test -s "$RUN/atlas/ATLAS.json"
echo "[PASS] N$N s$SEED atlas"
