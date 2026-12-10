#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg

if [[ "$SLURM_ARRAY_TASK_ID" == "51" ]]; then

    exec "$KH_PYTHON" -B \
        "$KH_CLEAN/smoke.py" shooting

else

    exec "$KH_PYTHON" -B \
        "$KH_CLEAN/smoke.py" \
        "$SLURM_ARRAY_TASK_ID"

fi
