#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg

exec "$KH_PYTHON" -B \
    "$KH_SHOOT/PIPELINE/time_direct_pinn.py" \
    --stage worker \
    --index "$SLURM_ARRAY_TASK_ID"
