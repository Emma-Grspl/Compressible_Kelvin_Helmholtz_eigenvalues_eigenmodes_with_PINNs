#!/bin/bash
#SBATCH --job-name=KH_atlas_MID
#SBATCH --output=slurm/log/%j_KH_atlas_MID.out
#SBATCH --error=slurm/log/%j_KH_atlas_MID.err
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

OUT="assets/pinn_subsonic/seedGEP_pq2d_ATLAS_MID_M010_070_eta0.35_0.55_ciIDW"
rm -rf "$OUT"

PYTHONPATH="$PWD:${PYTHONPATH:-}" \
python scripts/dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha.py \
  --output-dir "$OUT" \
  --device cuda \
  --mach-min 0.10 \
  --mach-max 0.70 \
  --eta-min 0.35 \
  --eta-max 0.55 \
  --anchor-mach-values "0.1 0.2 0.3 0.4 0.5 0.6 0.7" \
  --anchor-eta-values "0.35 0.40 0.45 0.50 0.55" \
  --eval-mach-values "0.15 0.25 0.35 0.45 0.55 0.65" \
  --eval-eta-values "0.375 0.425 0.475 0.525" \
  --epochs 18000 \
  --n-train 4096 \
  --n-sym 768 \
  --n-y 5001 \
  --ymax 80.0 \
  --central-ymax 20.0 \
  --sym-ymax 20.0 \
  --width 256 \
  --depth 7 \
  --n-freq 12 \
  --lr 2e-4 \
  --w-compat 35.0 \
  --w-ode 1.0 \
  --w-bc 30.0 \
  --w-gauge 100.0 \
  --w-q-center 2.0 \
  --w-parity 0.3 \
  --ci-idw-eta-scale 0.12 \
  --ci-idw-mach-scale 0.15 \
  --ci-idw-power 4.0
