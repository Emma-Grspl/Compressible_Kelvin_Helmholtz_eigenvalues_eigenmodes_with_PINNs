#!/bin/bash
#SBATCH --job-name=C50B_ATLAS
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00

set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONDONTWRITEBYTECODE=1

BUDGETS=(600 650 750 800 850)
N="${BUDGETS[$SLURM_ARRAY_TASK_ID]}"

BASE="$WORK/C50_N720_ANCHOR_BUDGET_ABLATION_V1/N$N"
CAMPAIGN="C50_N${N}_ANCHOR_BUDGET_V1"
RUN="$BASE/runs/$CAMPAIGN"

cd "$BASE"
export BASELINE_DIR="$PWD"

python -B scripts/preflight.py
python -B scripts/assemble_atlas.py --campaign "$CAMPAIGN"

test -s "$RUN/atlas/ATLAS.json"
echo "[PASS] Atlas N$N assembled"
