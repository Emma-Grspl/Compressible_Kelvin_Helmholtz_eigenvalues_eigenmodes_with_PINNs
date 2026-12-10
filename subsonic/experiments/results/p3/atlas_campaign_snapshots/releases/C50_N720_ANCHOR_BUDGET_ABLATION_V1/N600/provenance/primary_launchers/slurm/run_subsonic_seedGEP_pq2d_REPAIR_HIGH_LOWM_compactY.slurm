#!/bin/bash
#SBATCH --job-name=KH_rep_HLOWY
#SBATCH --output=slurm/log/%j_KH_rep_HLOWY.out
#SBATCH --error=slurm/log/%j_KH_rep_HLOWY.err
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

OUT="assets/pinn_subsonic/seedGEP_pq2d_REPAIR_HIGH_LOWM_compactY_M010_040_eta055_065_ciIDW"
rm -rf "$OUT"

PYTHONPATH="$PWD:${PYTHONPATH:-}" \
python scripts/dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha.py \
  --output-dir "$OUT" \
  --device cuda \
  --mach-min 0.10 \
  --mach-max 0.40 \
  --eta-min 0.55 \
  --eta-max 0.65 \
  --anchor-mach-values "0.10 0.15 0.20 0.25 0.30 0.35 0.40" \
  --anchor-eta-values "0.55 0.575 0.60 0.625 0.65" \
  --eval-mach-values "0.10 0.15 0.20 0.25 0.30 0.35 0.40" \
  --eval-eta-values "0.5625 0.5875 0.6125 0.6375" \
  --epochs 22000 \
  --n-train 6144 \
  --n-sym 1024 \
  --n-y 5001 \
  --ymax 30.0 \
  --central-ymax 8.0 \
  --sym-ymax 8.0 \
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
  --ci-idw-eta-scale 0.06 \
  --ci-idw-mach-scale 0.08 \
  --ci-idw-power 4.0
