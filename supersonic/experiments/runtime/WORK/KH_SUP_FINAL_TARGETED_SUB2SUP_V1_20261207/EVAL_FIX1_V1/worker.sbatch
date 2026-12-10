#!/usr/bin/env bash

set -euo pipefail

export PYTHONPATH="$HOME${PYTHONPATH:+:$PYTHONPATH}"

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

exec "$KH_PYTHON" -B \
    "$KH_TARGETED_EVAL/evaluate_targeted.py" \
    --stage worker \
    --index "$SLURM_ARRAY_TASK_ID"

