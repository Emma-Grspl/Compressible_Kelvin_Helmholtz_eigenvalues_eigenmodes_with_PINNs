#!/usr/bin/env bash

set -euo pipefail

export PYTHONPATH="$HOME${PYTHONPATH:+:$PYTHONPATH}"

export OMP_NUM_THREADS=10
export MKL_NUM_THREADS=10
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

echo "========== GPU RUNTIME =========="

hostname
nvidia-smi

echo "INDEX=$SLURM_ARRAY_TASK_ID"
echo "PYTHON=$KH_PYTHON"

echo "========== ROBUSTNESS PILOT =========="

"$KH_PYTHON" -B \
    "$KH_ROBUST/robustness.py" \
    --stage pilot \
    --index "$SLURM_ARRAY_TASK_ID"

echo "========== ROBUSTNESS FULL =========="

"$KH_PYTHON" -B \
    "$KH_ROBUST/robustness.py" \
    --stage full \
    --index "$SLURM_ARRAY_TASK_ID"

echo "ROBUSTNESS_WORKER_COMPLETE $SLURM_ARRAY_TASK_ID"

