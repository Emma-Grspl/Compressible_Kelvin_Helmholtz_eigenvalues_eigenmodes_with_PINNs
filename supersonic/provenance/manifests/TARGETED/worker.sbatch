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

echo "TASK=$SLURM_ARRAY_TASK_ID"
echo "PYTHON=$KH_PYTHON"

echo "========== TRAINING SMOKE =========="

"$KH_PYTHON" -B \
    "$KH_TARGETED/campaign.py" \
    --stage pilot \
    --index "$SLURM_ARRAY_TASK_ID"

echo "========== FULL TRAINING =========="

"$KH_PYTHON" -B \
    "$KH_TARGETED/campaign.py" \
    --stage full \
    --index "$SLURM_ARRAY_TASK_ID"

echo "TARGETED_WORKER_COMPLETE $SLURM_ARRAY_TASK_ID"

