#!/bin/bash
#SBATCH --job-name=KH_N76_PMOD_FREEZE
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00

export PYTHONDONTWRITEBYTECODE=1
ROOT="$WORK/KH_SUP_REF2000_V1"
BASE="$ROOT/experiments/baseline"
PLUS="$ROOT/experiments/baseline_plus_modale"
OUT="$ROOT/experiments/baseline_plus_modale_frozen"
TOOL="$PLUS/tools/extreme_and_freeze_v1/freeze_plus_modale_v1.py"
python3 -B "$TOOL" --baseline "$BASE" --plus "$PLUS" --out "$OUT" --freeze
