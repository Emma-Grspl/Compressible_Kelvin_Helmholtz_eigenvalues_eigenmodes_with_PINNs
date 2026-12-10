#!/bin/bash
#SBATCH --job-name=KH_A850_CLASS130
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00

# 13 array tasks * 10 NEW anchors each; PILOT computes only anchor 0.
: "${WORK:?WORK missing}"
PLAN="$WORK/KH_C50_N720_DATASETS_v1/TRAIN/ANCHOR_BUDGET_ABLATION_V1_20261103"
RUNNER="$PLAN/C50_N850_classical_reference_runner_v1.py"
OUT="$PLAN/NEW_130_CLASSICAL_RESULTS_v1"
REPO="$WORK/These_PINN_KH_RT"
START=$((SLURM_ARRAY_TASK_ID*10))
END=$((START+10))
if [ "${KH_PILOT:-0}" = 1 ]; then
    [ "$SLURM_ARRAY_TASK_ID" = 0 ] || exit 2
    START=0
    END=1
else
    # Run only after pilot result has been checked. The classically produced
    # sample may require spectral review, but must not be FAILED_NO_LABEL.
    python3 - "$OUT/NEW_130/0720_A850_0000.json" <<'PY_CHECK'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); assert p.is_file(), 'Pilot JSON missing'
s=json.loads(p.read_text())['status']
assert s in ('PROVISIONAL_NUMERIC_AGREEMENT_MODAL_AUDIT_REQUIRED','REQUIRES_SPECTRAL_REVIEW'), s
PY_CHECK
    [ $? -eq 0 ] || exit 3
fi
python3 -B "$RUNNER" \
    --repo "$REPO" --freeze "$PLAN" --out "$OUT" \
    compute --dataset TRAIN --start "$START" --end "$END"
