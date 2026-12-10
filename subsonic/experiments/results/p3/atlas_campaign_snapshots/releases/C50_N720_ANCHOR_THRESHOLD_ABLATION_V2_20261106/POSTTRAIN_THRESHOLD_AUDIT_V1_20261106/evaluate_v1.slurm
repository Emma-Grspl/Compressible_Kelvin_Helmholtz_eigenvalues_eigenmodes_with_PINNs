#!/bin/bash
#SBATCH --job-name=C50T_TEST
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --hint=nomultithread
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
BUDGETS=(660 670 680 690 700 710)
N="${BUDGETS[$SLURM_ARRAY_TASK_ID]}"
BASE="$WORK/C50_N720_ANCHOR_THRESHOLD_ABLATION_V2_20261106/N$N"
CAMPAIGN="C50_N${N}_ANCHOR_THRESHOLD_V2"
RUN="$BASE/runs/$CAMPAIGN"
SNAPSHOT=sealed_test2000_v1
TEST_SHA=99469ae5cbd89fc223769599585b647f7a1882ce22221e76ccd0bfba5b704683
cd "$BASE"
export BASELINE_DIR="$PWD"
test -s "$RUN/atlas/ATLAS.json"
test -s "$RUN/sealed_references/$SNAPSHOT/ACCEPTED_LABELS.json"
test ! -e "$RUN/final_evaluation"
echo "$TEST_SHA  $RUN/sealed_references/$SNAPSHOT/ACCEPTED_LABELS.json" | sha256sum -c -
srun python -B scripts/evaluate_final.py --campaign "$CAMPAIGN" \
  --accepted-test-manifest-sha256 "$TEST_SHA" \
  --reference-snapshot "$SNAPSHOT"
test -s "$RUN/final_evaluation/SUMMARY.json"
test -s "$RUN/final_evaluation/SEALED_RESULTS.csv"
echo "[PASS] N$N TEST2000"
