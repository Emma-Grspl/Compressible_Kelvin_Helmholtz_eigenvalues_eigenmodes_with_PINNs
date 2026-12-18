#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${WORK:?WORK absent}"
: "${KH_PYTHON:?KH_PYTHON absent}"
: "${KH_WAVE:?KH_WAVE absent}"
: "${KH_WORKER:?KH_WORKER absent}"
"$KH_PYTHON" -B -c 'import numpy, scipy, pandas; print("PYTHON_IMPORT_OK", flush=True)'
exec "$KH_PYTHON" -B "$KH_WORKER" --index "${SLURM_ARRAY_TASK_ID:?}" --wave "$KH_WAVE"
