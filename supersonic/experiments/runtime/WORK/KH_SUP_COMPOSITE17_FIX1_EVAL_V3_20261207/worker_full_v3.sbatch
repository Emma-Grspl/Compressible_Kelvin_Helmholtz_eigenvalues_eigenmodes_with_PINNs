#!/usr/bin/env bash

# Applies only inside the SLURM worker, not the SSH shell.
set -euo pipefail

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

echo "========== RUNTIME =========="
echo "HOST=$(hostname)"
echo "INDEX=$SLURM_ARRAY_TASK_ID"
echo "PYTHON=$KH_PYTHON"
echo "PYTHONPATH=$PYTHONPATH"
echo "EVALUATOR=$KH_ATLAS17_EVALUATOR"

echo "========== V3 SMOKE GATE =========="

"$KH_PYTHON" -B     "$KH_ATLAS17_EVAL_OUT/smoke.py"     "$SLURM_ARRAY_TASK_ID"

echo "========== FULL FIX1 EVALUATION =========="

"$KH_PYTHON" -B     "$KH_ATLAS17_EVALUATOR"     --stage worker     --out "$KH_ATLAS17_EVAL_OUT"     --index "$SLURM_ARRAY_TASK_ID"

echo "FULL_WORKER_EXECUTION_COMPLETE $SLURM_ARRAY_TASK_ID"
