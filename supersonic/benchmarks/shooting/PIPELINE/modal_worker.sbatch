#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg

export PYTHONPATH="$HOME${PYTHONPATH:+:$PYTHONPATH}"

STAGE="$1"
PHASE="$2"

if [[ "$STAGE" == "worker" ]]; then

    exec "$KH_PYTHON" -B \
        "$KH_SHOOT/PIPELINE/shooting_modal_fix1.py" \
        --stage worker \
        --phase "$PHASE" \
        --index "$SLURM_ARRAY_TASK_ID"

else

    exec "$KH_PYTHON" -B \
        "$KH_SHOOT/PIPELINE/shooting_modal_fix1.py" \
        --stage report \
        --phase "$PHASE"

fi
