#!/usr/bin/env bash
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

exec "${KH_PYTHON:-python3}" -B "$KH_ATLAS17_EVAL_OUT/smoke.py" "$SLURM_ARRAY_TASK_ID"
