#!/bin/bash
#SBATCH --job-name=KH_STAGE3_FREEZE
#SBATCH --partition=cpu_p1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

ROOT="$WORK/KH_SUP_REF2000_V1"
STAGE3="$ROOT/experiments/new_baseline_complete"
B="$ROOT/experiments/baseline_plus_modale_frozen"
OUT="$ROOT/experiments/new_baseline_complete_frozen"
python3 -B "$STAGE3/tools/freeze_stage3_v1.py" \
    --stage3 "$STAGE3" \
    --frozen-b "$B" \
    --out "$OUT" \
    --freeze
