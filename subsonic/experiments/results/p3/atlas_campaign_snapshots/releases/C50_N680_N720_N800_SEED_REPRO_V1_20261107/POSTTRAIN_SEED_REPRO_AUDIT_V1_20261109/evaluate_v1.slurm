#!/bin/bash
#SBATCH --job-name=C50R_TEST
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
BUDGETS=(680 720 800)
SEEDS=(2345 3456)
N="${BUDGETS[$((SLURM_ARRAY_TASK_ID / 2))]}"
SEED="${SEEDS[$((SLURM_ARRAY_TASK_ID % 2))]}"
BASE="$WORK/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N${N}/seed_${SEED}"
CAMP="C50_N${N}_SEED${SEED}_REPRO_V1"
RUN="$BASE/runs/$CAMP"
SNAPSHOT=sealed_test2000_v1
TEST_SHA=99469ae5cbd89fc223769599585b647f7a1882ce22221e76ccd0bfba5b704683
cd "$BASE"
export BASELINE_DIR="$PWD"
test -s "$RUN/atlas/ATLAS.json"
test -s "$RUN/sealed_references/$SNAPSHOT/ACCEPTED_LABELS.json"
test ! -e "$RUN/final_evaluation"
echo "$TEST_SHA  $RUN/sealed_references/$SNAPSHOT/ACCEPTED_LABELS.json" | sha256sum -c -
srun python -B scripts/evaluate_final.py --campaign "$CAMP" \
  --accepted-test-manifest-sha256 "$TEST_SHA" \
  --reference-snapshot "$SNAPSHOT"
test -s "$RUN/final_evaluation/SUMMARY.json"
test -s "$RUN/final_evaluation/SEALED_RESULTS.csv"
echo "[PASS] N$N s$SEED TEST2000"
