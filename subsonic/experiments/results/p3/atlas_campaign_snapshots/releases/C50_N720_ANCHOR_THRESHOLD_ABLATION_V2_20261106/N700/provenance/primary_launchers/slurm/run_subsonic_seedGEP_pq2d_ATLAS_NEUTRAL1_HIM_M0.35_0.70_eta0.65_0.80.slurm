#!/bin/bash
#SBATCH --job-name=KH_NEUTRAL1_HIM
#SBATCH --output=slurm/log/%j_KH_NEUTRAL1_HIM.out
#SBATCH --error=slurm/log/%j_KH_NEUTRAL1_HIM.err
#SBATCH --time=14:00:00
#SBATCH --partition=gpu_p2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --account=fdb@v100

module purge
module load pytorch-gpu/py3/2.1.1

cd $WORK/These_PINN_KH_RT
set +H

OUT="assets/pinn_subsonic/seedGEP_pq2d_ATLAS_NEUTRAL1_HIM_M0.35_0.70_eta0.65_0.80_ciIDW"
rm -rf "$OUT"

PYTHONPATH="$PWD:${PYTHONPATH:-}" \
python scripts/dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha.py \
  --output-dir "$OUT" \
  --device cuda \
  --mach-min 0.35 \
  --mach-max 0.70 \
  --eta-min 0.65 \
  --eta-max 0.80 \
  --anchor-mach-values "0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70" \
  --anchor-eta-values "0.65 0.6875 0.725 0.7625 0.80" \
  --eval-mach-values "0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70" \
  --eval-eta-values "0.6625 0.70 0.7375 0.775" \
  --epochs 24000 \
  --n-train 8192 \
  --n-sym 1024 \
  --n-y 7001 \
  --ymax 45.0 \
  --central-ymax 12.0 \
  --sym-ymax 12.0 \
  --width 384 \
  --depth 8 \
  --n-freq 16 \
  --lr 2e-4 \
  --w-compat 50.0 \
  --w-ode 1.0 \
  --w-bc 60.0 \
  --w-gauge 120.0 \
  --w-q-center 2.0 \
  --w-parity 0.5 \
  --ci-idw-eta-scale 0.05 \
  --ci-idw-mach-scale 0.08 \
  --ci-idw-power 4.0
