#!/bin/bash
#SBATCH --job-name=KH_N85_14charts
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
KIT="$ROOT/experiments/new_baseline_complete"
FROZEN="$ROOT/experiments/baseline_plus_modale_frozen"
DATA="$KIT/payload"
CHARTS=(C40 C41)
CHART="${CHARTS[$SLURM_ARRAY_TASK_ID]}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$DATA/code:${PYTHONPATH:-}"
python -B "$KIT/tools/build_atlas14_v1.py" --frozen "$FROZEN" --geometry "$KIT/geometry_v1" --classical "$KIT/classical_new9_v1" --out "$DATA" --preflight --verify-chart "$CHART"
if [[ -e "$DATA/runs/$CHART" ]]; then echo "[STOP] Chart run already exists: $CHART"; exit 4; fi
mkdir -p "$DATA/runs/$CHART"
cd "$DATA/code"
echo "[RUN] $CHART full spectrum+modal training 10000 steps; old twelve fixed"
srun python -B "$DATA/code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py" \
 --config "$DATA/configs/$CHART.json" --output-dir "$DATA/runs/$CHART" \
 --device cuda --prefit-steps 2000 --modal-steps 4000 --joint-steps 4000 \
 --spectral-lr 2e-4 --modal-lr 1e-4 --joint-spectral-lr 5e-5 --joint-modal-lr 5e-5 \
 --n-interior 1024 --n-boundary 96 --print-every 100 --overwrite
printf '[DONE] chart=%s\n' "$CHART"
