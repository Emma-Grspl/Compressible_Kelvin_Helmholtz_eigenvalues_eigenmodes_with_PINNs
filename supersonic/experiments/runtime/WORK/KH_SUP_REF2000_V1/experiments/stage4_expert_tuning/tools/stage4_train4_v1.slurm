#!/bin/bash
#SBATCH --job-name=KH_S4_AB_TRAIN
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --hint=nomultithread
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
ROOT="$WORK/KH_SUP_REF2000_V1"
S4="$ROOT/experiments/stage4_expert_tuning"
FROZEN="$ROOT/experiments/new_baseline_complete_frozen"
CL="$S4/classical_AB14_v1"
PROPOSALS="$S4/audits/stage4_AB_targets_v1"
P="$S4/experiments/S4_AB_ANCHOR_DENSITY_V1/payload"
CHARTS=(C00 C01 C40 C41)
STEMS=(S4_A1_C00 S4_A1_C01 S4_B1_C40 S4_B1_C41)
CHART="${CHARTS[$SLURM_ARRAY_TASK_ID]}"
STEM="${STEMS[$SLURM_ARRAY_TASK_ID]}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$P/code:${PYTHONPATH:-}"
python -B "$S4/tools/build_stage4_ab_v1.py" \
 --frozen3 "$FROZEN" --classical "$CL" --proposals "$PROPOSALS" --out "$P" --preflight --verify-chart "$CHART"
if [[ -e "$P/runs/$STEM" ]]; then echo "[STOP] Existing run: $STEM"; exit 3; fi
mkdir "$P/runs/$STEM"
cd "$P/code"
echo "[S4 RUN] $STEM; unchanged architecture/loss/seed/10k-step budget, anchor density only"
srun python -B "$P/code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py" \
 --config "$P/configs/$STEM.json" --output-dir "$P/runs/$STEM" \
 --device cuda --prefit-steps 2000 --modal-steps 4000 --joint-steps 4000 \
 --spectral-lr 2e-4 --modal-lr 1e-4 --joint-spectral-lr 5e-5 --joint-modal-lr 5e-5 \
 --n-interior 1024 --n-boundary 96 --print-every 100 --overwrite
printf '[S4 DONE] chart=%s\n' "$STEM"
