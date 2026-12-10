#!/bin/bash
#SBATCH --job-name=C50B_TEST
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --hint=nomultithread

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

BUDGETS=(600 650 750 800 850)
N="${BUDGETS[$SLURM_ARRAY_TASK_ID]}"

BASE="$WORK/C50_N720_ANCHOR_BUDGET_ABLATION_V1/N$N"
CAMPAIGN="C50_N${N}_ANCHOR_BUDGET_V1"
RUN="$BASE/runs/$CAMPAIGN"

TEST_SHA="99469ae5cbd89fc223769599585b647f7a1882ce22221e76ccd0bfba5b704683"
SNAPSHOT="sealed_test2000_v1"

cd "$BASE"
export BASELINE_DIR="$PWD"

test -s "$RUN/atlas/ATLAS.json"
test -s "$RUN/sealed_references/$SNAPSHOT/ACCEPTED_LABELS.json"

echo "$TEST_SHA  $RUN/sealed_references/$SNAPSHOT/ACCEPTED_LABELS.json" \
    | sha256sum -c -

test ! -e "$RUN/final_evaluation"

echo "[START] Evaluation TEST2000 N$N"

srun python -B scripts/evaluate_final.py \
    --campaign "$CAMPAIGN" \
    --accepted-test-manifest-sha256 "$TEST_SHA" \
    --reference-snapshot "$SNAPSHOT"

echo "[PASS] Evaluation N$N terminée"
