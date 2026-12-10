#!/bin/bash
#SBATCH --job-name=KH_BLM_CONT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT="$WORK/KH_SUP_REF2000_V1"
S4="$ROOT/experiments/stage4_expert_tuning"
CODE="$S4/tools/blumen_continuation_v1.py"
OUT="$S4/classical_A2_Blumen_continuation_v1"
cd "$ROOT/experiments/baseline/campaign/p1_calibration_v1/code"
python3 -B "$CODE" --s4 "$S4" --out "$OUT" --preflight
srun python3 -B "$CODE" --s4 "$S4" --out "$OUT" --run
