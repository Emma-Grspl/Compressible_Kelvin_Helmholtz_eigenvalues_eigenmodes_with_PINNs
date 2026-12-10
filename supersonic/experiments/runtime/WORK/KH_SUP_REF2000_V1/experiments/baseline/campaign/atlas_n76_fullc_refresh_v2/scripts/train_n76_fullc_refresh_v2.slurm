#!/bin/bash
#SBATCH --job-name=KH_N76_REFRESH_V2
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --hint=nomultithread
#SBATCH --account=fdb@v100

# The historical trainer is invoked unchanged; the only scientific change is
# the cr,ci values in new, separately frozen per-chart input CSV files.
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
ROOT="$WORK/KH_SUP_REF2000_V1"
REPO="$WORK/These_PINN_KH_RT"
ANCHORS="$ROOT/atlas_n76_anchors_rebuild_v2"
KIT="$ROOT/atlas_n76_fullc_refresh_v2"
OUT="$KIT/payload"
CHARTS=(C00 C01 C02 C10 C11 C12 C20 C21 C22 C30 C31 C32)
CHART="${CHARTS[$SLURM_ARRAY_TASK_ID]}"
cd "$REPO" || exit 2
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
SCRIPT="$KIT/scripts/prepare_n76_fullc_refresh_v2.py"
TRAINER="$REPO/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py"
CONFIG="$OUT/configs/$CHART.json"
OUTPUT="$OUT/runs/$CHART"
# An existing directory is NOT safe to overwrite, even though the historical
# command includes --overwrite for CLI fidelity.
if [[ -e "$OUTPUT" ]]; then echo "[STOP] output exists: $OUTPUT";exit 4;fi
python -B "$SCRIPT" --repo "$REPO" --anchors "$ANCHORS" --out "$OUT" --verify-chart "$CHART"
mkdir -p "$OUTPUT"
echo "[RUN] chart=$CHART job=$SLURM_JOB_ID from scratch, original trainer, refreshed spectra only"
srun python -B "$TRAINER" \
  --config "$CONFIG" \
  --output-dir "$OUTPUT" \
  --device cuda \
  --prefit-steps 2000 \
  --modal-steps 4000 \
  --joint-steps 4000 \
  --spectral-lr 2e-4 \
  --modal-lr 1e-4 \
  --joint-spectral-lr 5e-5 \
  --joint-modal-lr 5e-5 \
  --n-interior 1024 \
  --n-boundary 96 \
  --print-every 100 \
  --overwrite
printf '[DONE] chart=%s\n' "$CHART"
