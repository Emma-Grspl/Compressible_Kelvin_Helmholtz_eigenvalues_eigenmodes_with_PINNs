#!/bin/bash
#SBATCH --job-name=KH_VLOWMQ
#SBATCH --output=slurm/log/%j_KH_VLOWMQ.out
#SBATCH --error=slurm/log/%j_KH_VLOWMQ.err
#SBATCH --time=10:00:00
#SBATCH --partition=gpu_p2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --account=fdb@v100

module purge
module load pytorch-gpu/py3/2.1.1

cd $WORK/These_PINN_KH_RT
set +H

OUT="assets/pinn_subsonic/seedGEP_pQscaled2d_ATLAS_VLOW_MOD_M010_070_eta012_025_ciIDW"
rm -rf "$OUT"

PYTHONPATH="$PWD:${PYTHONPATH:-}" \
python scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py \
  --output-dir "$OUT" \
  --device cuda \
  --mach-min 0.10 \
  --mach-max 0.70 \
  --eta-min 0.12 \
  --eta-max 0.25 \
  --anchor-mach-values "0.10 0.20 0.30 0.40 0.50 0.60 0.70" \
  --anchor-eta-values "0.12 0.15 0.18 0.21 0.25" \
  --eval-mach-values "0.15 0.25 0.35 0.45 0.55 0.65" \
  --eval-eta-values "0.135 0.165 0.195 0.225" \
  --epochs 18000 \
  --n-train 6144 \
  --n-sym 1024 \
  --n-y 6001 \
  --ymax 120.0 \
  --central-ymax 30.0 \
  --sym-ymax 30.0 \
  --width 320 \
  --depth 8 \
  --n-freq 14 \
  --lr 2e-4 \
  --w-compat 50.0 \
  --w-ode 1.0 \
  --w-bc 50.0 \
  --w-gauge 100.0 \
  --w-q-center 2.0 \
  --w-parity 0.5 \
  --ci-idw-eta-scale 0.05 \
  --ci-idw-mach-scale 0.12 \
  --ci-idw-power 4.0
