#!/bin/bash
#SBATCH --job-name=KH_N76_MODAL_V1
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --hint=nomultithread
#SBATCH --account=fdb@v100
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
ROOT="$WORK/KH_SUP_REF2000_V1"
KIT="$ROOT/experiments/baseline_plus_modale"
BASE="$ROOT/experiments/baseline"
DATA="$KIT/payload"
CHARTS=(C00 C01 C02 C10 C11 C12 C20 C21 C22 C30 C31 C32)
CHART="${CHARTS[$SLURM_ARRAY_TASK_ID]}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$DATA/code:${PYTHONPATH:-}"
cd "$DATA/code"
python -B "$KIT/tools/prepare_baseline_plus_modale_v1.py" --baseline "$BASE" --out "$DATA" --verify-chart "$CHART"
OUTPUT="$DATA/runs/$CHART"
if [[ -e "$OUTPUT" ]]; then echo "[STOP] Run already exists $OUTPUT"; exit 4; fi
mkdir -p "$OUTPUT"
echo "[RUN] $CHART spectral+modal 76 anchors, 12 fixed charts, 10000 historical steps, from scratch"
srun python -B "$DATA/code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py" \
 --config "$DATA/configs/$CHART.json" \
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
