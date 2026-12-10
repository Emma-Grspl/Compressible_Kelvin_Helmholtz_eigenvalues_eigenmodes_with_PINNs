#!/bin/bash
#SBATCH --job-name=C50R_DIAG
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --hint=nomultithread
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BUDGETS=(680 720 800)
SEEDS=(2345 3456)
N="${BUDGETS[$((SLURM_ARRAY_TASK_ID / 100))]}"
SEED="${SEEDS[$(((SLURM_ARRAY_TASK_ID % 100) / 50))]}"
INDEX="$((SLURM_ARRAY_TASK_ID % 50))"
BASE="$WORK/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N${N}/seed_${SEED}"
CAMP="C50_N${N}_SEED${SEED}_REPRO_V1"
RUN="$BASE/runs/$CAMP"
cd "$BASE"
export BASELINE_DIR="$PWD"
CHART=$(python - "$INDEX" <<'PYCHART'
import csv,sys
with open('configs/INDEX.tsv',newline='') as f:
    rows=list(csv.DictReader(f,delimiter='\t'))
assert len(rows)==50
print(rows[int(sys.argv[1])]['chart'])
PYCHART
)
test -f "$RUN/$CHART/joint/COMPLETE.json"
srun python -B scripts/diagnose_train.py --campaign "$CAMP" --chart "$CHART"
test -s "$RUN/$CHART/diagnostics/TRAIN_METRICS.csv"
echo "[PASS] N$N s$SEED $CHART"
