#!/usr/bin/env bash

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

export PYTHONPATH="$HOME${PYTHONPATH:+:$PYTHONPATH}"

exec "$KH_PYTHON" -B \
    "$KH_SHOOT/PIPELINE/shooting_roots.py" \
    --stage worker \
    --phase "$KH_PHASE" \
    --index "$SLURM_ARRAY_TASK_ID"
