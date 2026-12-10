#!/bin/bash
#SBATCH --job-name=KH_N76_FREEZE
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=08:00:00

module purge
module load pytorch-gpu/py3/2.1.1

ROOT="$WORK/KH_SUP_REF2000_V1"
REPO="$WORK/These_PINN_KH_RT"
KIT="$ROOT/atlas_n76_baseline_modal_audit_v1"
OUT="$ROOT/experiments/baseline"

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

python -B "$KIT/scripts/freeze_baseline_n76_v1.py" \
    --root "$ROOT" --repo "$REPO" --kit "$KIT" --out "$OUT" --freeze
