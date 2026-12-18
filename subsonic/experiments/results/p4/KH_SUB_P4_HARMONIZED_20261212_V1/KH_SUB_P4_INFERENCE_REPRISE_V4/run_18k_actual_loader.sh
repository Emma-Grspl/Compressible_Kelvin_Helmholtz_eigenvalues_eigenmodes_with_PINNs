#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
V4="$HOME/KH_SUB_P4_INFERENCE_REPRISE_V4"
ROOT="$WORK/KH_SUBSONIC"
OUT="$ROOT/02_P4/P4_DIRECT_MODAL_COMMON_FINAL_V1_20261211"
OVERLAY="$SCRATCH/KH_SUB_P4_INFERENCE_MINIMAL_20261211/overlay"
PY="$(python3 -c 'import sys; print(sys.executable)')"
cd "$ROOT"
for i in 0 1 2 3 4 5 6 7 8;do
  echo "SMOKE_CONFIG $i"; "$PY" -u -B "$V4/direct_common_actual_loader.py" --work "$OVERLAY" --base "$ROOT" --out "$OUT" --index "$i" --smoke
done
for i in 0 1 2 3 4 5 6 7 8;do
  echo "INFERENCE_CONFIG $i"; "$PY" -u -B "$V4/direct_common_actual_loader.py" --work "$OVERLAY" --base "$ROOT" --out "$OUT" --index "$i"
done
"$PY" -u -B "$V4/finalize.py" --out "$OUT"
test -s "$OUT/DIRECT_COMMON241_CONSOLIDATED.json"
echo "SUCCESS_18000_COMMON241"
