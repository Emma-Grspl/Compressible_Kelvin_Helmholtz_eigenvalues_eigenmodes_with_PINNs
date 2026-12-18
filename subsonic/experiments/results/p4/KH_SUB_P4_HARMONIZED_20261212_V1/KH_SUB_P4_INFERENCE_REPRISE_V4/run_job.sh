#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
onerr() { echo "PIPELINE_FAILED at line $1; traceback in .err, progress in .out" >&2; }
trap 'onerr "$LINENO"' ERR
cd "$KH_ROOT"
echo '========== STAGE OR RESUME ORIGINAL CHECKPOINTS ON SCRATCH =========='
"$KH_PY" -u -B "$KH_HERE/stage_minimal.py" --archive "$KH_ARCH" --scratch "${SCRATCH:?}" --work "$KH_WORK"
echo '========== VERIFY ALL NINE FROZEN PREDICTORS =========='
for i in 0 1 2 3 4 5 6 7 8;do
 echo "SMOKE_CONFIG $i";
 "$KH_PY" -u -B "$KH_HERE/direct_common.py" --work "$KH_OVERLAY" --base "$KH_ROOT" --out "$KH_OUT" --index "$i" --smoke
done
echo '========== RUN 18,000 DIRECT MODAL INFERENCES =========='
for i in 0 1 2 3 4 5 6 7 8;do
 echo "PRODUCTION_CONFIG $i";
 "$KH_PY" -u -B "$KH_HERE/direct_common.py" --work "$KH_OVERLAY" --base "$KH_ROOT" --out "$KH_OUT" --index "$i"
done
echo '========== CONSOLIDATE 9 x 2,000 =========='
if [ ! -s "$KH_OUT/DIRECT_COMMON241_CONSOLIDATED.json" ];then
 "$KH_PY" -u -B "$KH_HERE/finalize.py" --out "$KH_OUT"
else
 echo 'ALREADY_CONSOLIDATED'
fi
echo 'SUCCESS: 18000 MODE EVALUATIONS COMPLETE'
