#!/bin/bash
#SBATCH --job-name=KH_NEUTRAL2_HIM
#SBATCH --output=slurm/log/%j_KH_NEUTRAL2_HIM.out
#SBATCH --error=slurm/log/%j_KH_NEUTRAL2_HIM.err
#SBATCH --time=16:00:00
#SBATCH --partition=gpu_p2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --account=fdb@v100

module purge
module load pytorch-gpu/py3/2.1.1

cd $WORK/These_PINN_KH_RT
set +H

OUT="assets/pinn_subsonic/seedGEP_pq2d_ATLAS_NEUTRAL2_HIM_M0.35_0.70_eta0.80_0.92_ciIDW"
rm -rf "$OUT"

PYTHONPATH="$PWD:${PYTHONPATH:-}" \
python scripts/dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha.py \
  --output-dir "$OUT" \
  --device cuda \
  --mach-min 0.35 \
  --mach-max 0.70 \
  --eta-min 0.80 \
  --eta-max 0.92 \
  --anchor-mach-values "0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70" \
  --anchor-eta-values "0.80 0.83 0.86 0.89 0.92" \
  --eval-mach-values "0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70" \
  --eval-eta-values "0.815 0.845 0.875 0.905" \
  --epochs 26000 \
  --n-train 8192 \
  --n-sym 1024 \
  --n-y 7001 \
  --ymax 36.0 \
  --central-ymax 10.0 \
  --sym-ymax 10.0 \
  --width 384 \
  --depth 8 \
  --n-freq 16 \
  --lr 2e-4 \
  --w-compat 50.0 \
  --w-ode 1.0 \
  --w-bc 70.0 \
  --w-gauge 120.0 \
  --w-q-center 2.0 \
  --w-parity 0.5 \
  --ci-idw-eta-scale 0.04 \
  --ci-idw-mach-scale 0.08 \
  --ci-idw-power 4.0
