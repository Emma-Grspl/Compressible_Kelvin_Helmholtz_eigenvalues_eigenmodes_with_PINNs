#!/bin/bash
#SBATCH --job-name=KH_P12_MODAL
#SBATCH --partition=cpu_p1
#SBATCH --account=fdb@cpu
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00

set -euo pipefail

: "${VALIDATOR:?}"
: "${PYEXE:?}"
: "${BASE:?}"
: "${MODE:?}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

case "$MODE" in
  pilot)
    DEST="$BASE/PILOT"
    ;;
  full)
    DEST="$BASE/FULL"
    ;;
  *)
    echo "STOP: MODE invalide"
    exit 2
    ;;
esac

"$PYEXE" -B "$VALIDATOR" "$MODE" --out "$DEST"

echo "MODAL_${MODE}_JOB_COMPLETE"
