#!/bin/bash
#SBATCH --job-name=KH_VLOW_Q
#SBATCH --output=slurm/log/%j_KH_VLOW_Q.out
#SBATCH --error=slurm/log/%j_KH_VLOW_Q.err
#SBATCH --time=12:00:00
#SBATCH --partition=gpu_p2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --account=fdb@v100

module purge
module load pytorch-gpu/py3/2.1.1

cd $WORK/These_PINN_KH_RT
set +H

OUT="assets/pinn_subsonic/seedGEP_pQscaled2d_ATLAS_VLOW_EXTREME_M010_070_eta005_012_ciIDW"
rm -rf "$OUT"

PYTHONPATH="$PWD:${PYTHONPATH:-}" \
python scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py \
  --output-dir "$OUT" \
  --device cuda \
  --mach-min 0.10 \
  --mach-max 0.70 \
  --eta-min 0.05 \
  --eta-max 0.12 \
  --anchor-mach-values "0.10 0.20 0.30 0.40 0.50 0.60 0.70" \
  --anchor-eta-values "0.05 0.065 0.08 0.10 0.12" \
  --eval-mach-values "0.15 0.25 0.35 0.45 0.55 0.65" \
  --eval-eta-values "0.06 0.075 0.095 0.115" \
  --epochs 22000 \
  --n-train 8192 \
  --n-sym 1024 \
  --n-y 7001 \
  --ymax 220.0 \
  --central-ymax 55.0 \
  --sym-ymax 55.0 \
  --width 384 \
  --depth 8 \
  --n-freq 16 \
  --lr 2e-4 \
  --w-compat 50.0 \
  --w-ode 1.0 \
  --w-bc 60.0 \
  --w-gauge 100.0 \
  --w-q-center 2.0 \
  --w-parity 0.5 \
  --ci-idw-eta-scale 0.03 \
  --ci-idw-mach-scale 0.10 \
  --ci-idw-power 4.0
