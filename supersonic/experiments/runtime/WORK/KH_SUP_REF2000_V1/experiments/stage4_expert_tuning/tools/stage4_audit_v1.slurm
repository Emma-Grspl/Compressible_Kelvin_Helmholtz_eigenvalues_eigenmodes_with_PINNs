#!/bin/bash
#SBATCH --job-name=KH_S4_AB_AUDIT
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
ROOT="$WORK/KH_SUP_REF2000_V1"
S4="$ROOT/experiments/stage4_expert_tuning"
P="$S4/experiments/S4_AB_ANCHOR_DENSITY_V1/payload"
OUT="$S4/experiments/S4_AB_ANCHOR_DENSITY_V1/audits/ref2000_AB_v1"
mkdir -p "$(dirname "$OUT")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$P/code:${PYTHONPATH:-}"
cd "$P/code"
python -B "$S4/tools/audit_stage4_ab_v1.py" \
 --payload "$P" --frozen3 "$ROOT/experiments/new_baseline_complete_frozen" --out "$OUT"
