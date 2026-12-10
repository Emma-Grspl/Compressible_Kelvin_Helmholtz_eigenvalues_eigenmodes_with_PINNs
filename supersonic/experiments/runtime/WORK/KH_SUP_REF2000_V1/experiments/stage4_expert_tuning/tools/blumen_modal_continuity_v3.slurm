#!/bin/bash
#SBATCH --job-name=KH_BLM_MODE_V3
#SBATCH --partition=cpu_p1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2

module purge
module load pytorch-gpu/py3/2.1.1

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

ROOT="$WORK/KH_SUP_REF2000_V1"
S4="$ROOT/experiments/stage4_expert_tuning"
OUT="$S4/classical_A2_Blumen_modal_continuity_v3"
python3 -B "$S4/tools/blumen_modal_continuity_v3.py" \
  --s4 "$S4" --out "$OUT" --run
