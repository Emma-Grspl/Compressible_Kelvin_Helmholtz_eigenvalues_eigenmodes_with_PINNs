#!/bin/bash
#SBATCH --job-name=KH_SUP_ANCHOR_N76
#SBATCH --array=0-75%6
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1

module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT="$WORK/KH_SUP_REF2000_V1"
REPO="$WORK/These_PINN_KH_RT"
OUT="$ROOT/atlas_n76_anchors_rebuild_v2"
P1="$ROOT/p1_calibration_v1"
cd "$P1/code" || exit 20
python "$OUT/scripts/kh_sup_atlas_n76_anchor_rebuild_v2.py" \
 --repo "$REPO" --audit "$ROOT/ref2000_branch_audit_v1/results" \
 --p1 "$P1" --v5 "$ROOT/p1_robust_reaudit_v5" \
 --p3 "$ROOT/p3_branch_modal_qual_v1" --out "$OUT" \
 --task "$SLURM_ARRAY_TASK_ID"
