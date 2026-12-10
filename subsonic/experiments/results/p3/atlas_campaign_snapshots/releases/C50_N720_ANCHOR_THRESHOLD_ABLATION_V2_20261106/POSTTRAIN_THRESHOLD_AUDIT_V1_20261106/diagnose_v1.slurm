#!/bin/bash
#SBATCH --job-name=C50T_DIAG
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
BUDGETS=(660 670 680 690 700 710)
N="${BUDGETS[$((SLURM_ARRAY_TASK_ID / 50))]}"
INDEX="$((SLURM_ARRAY_TASK_ID % 50))"
BASE="$WORK/C50_N720_ANCHOR_THRESHOLD_ABLATION_V2_20261106/N$N"
CAMPAIGN="C50_N${N}_ANCHOR_THRESHOLD_V2"
RUN="$BASE/runs/$CAMPAIGN"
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
srun python -B scripts/diagnose_train.py --campaign "$CAMPAIGN" --chart "$CHART"
test -s "$RUN/$CHART/diagnostics/TRAIN_METRICS.csv"
echo "[PASS] N$N $CHART"
