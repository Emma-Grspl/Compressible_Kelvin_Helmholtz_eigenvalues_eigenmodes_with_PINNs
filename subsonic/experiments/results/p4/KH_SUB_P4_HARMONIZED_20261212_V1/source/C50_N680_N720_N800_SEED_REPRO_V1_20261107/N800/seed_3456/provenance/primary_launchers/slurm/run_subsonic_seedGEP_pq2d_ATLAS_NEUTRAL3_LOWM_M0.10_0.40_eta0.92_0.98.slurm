#!/bin/bash
#SBATCH --job-name=KH_NEUTRAL3_LOWM
#SBATCH --output=slurm/log/%j_KH_NEUTRAL3_LOWM.out
#SBATCH --error=slurm/log/%j_KH_NEUTRAL3_LOWM.err
#SBATCH --time=18:00:00
#SBATCH --partition=gpu_p2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --account=fdb@v100

module purge
module load pytorch-gpu/py3/2.1.1

cd $WORK/These_PINN_KH_RT
set +H

OUT="assets/pinn_subsonic/seedGEP_pq2d_ATLAS_NEUTRAL3_LOWM_M0.10_0.40_eta0.92_0.98_ciIDW"
rm -rf "$OUT"

PYTHONPATH="$PWD:${PYTHONPATH:-}" \
python scripts/dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha.py \
  --output-dir "$OUT" \
  --device cuda \
  --mach-min 0.10 \
  --mach-max 0.40 \
  --eta-min 0.92 \
  --eta-max 0.98 \
  --anchor-mach-values "0.10 0.15 0.20 0.25 0.30 0.35 0.40" \
  --anchor-eta-values "0.92 0.935 0.95 0.965 0.98" \
  --eval-mach-values "0.10 0.15 0.20 0.25 0.30 0.35 0.40" \
  --eval-eta-values "0.9275 0.9425 0.9575 0.9725" \
  --epochs 30000 \
  --n-train 8192 \
  --n-sym 1024 \
  --n-y 7001 \
  --ymax 18.0 \
  --central-ymax 5.0 \
  --sym-ymax 5.0 \
  --width 384 \
  --depth 8 \
  --n-freq 16 \
  --lr 1.5e-4 \
  --w-compat 60.0 \
  --w-ode 1.0 \
  --w-bc 80.0 \
  --w-gauge 150.0 \
  --w-q-center 2.0 \
  --w-parity 0.6 \
  --ci-idw-eta-scale 0.02 \
  --ci-idw-mach-scale 0.08 \
  --ci-idw-power 4.0
