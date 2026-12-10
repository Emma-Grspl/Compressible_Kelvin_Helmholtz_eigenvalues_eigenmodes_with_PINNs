#!/bin/bash
#SBATCH --job-name=HM2_VLOW_MOD
#SBATCH --output=slurm/log/%j_HM2_VLOW_MOD.out
#SBATCH --error=slurm/log/%j_HM2_VLOW_MOD.err
#SBATCH --time=20:00:00
#SBATCH --partition=gpu_p13
#SBATCH -A fdb@v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread

module purge
module load pytorch-gpu/py3/2.1.1

cd $WORK/These_PINN_KH_RT
set +H

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

python scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py \
  --output-dir assets/pinn_subsonic/local_atlas_ext_M005_098_eta005_098/seedGEP_pQscaled2d_ATLAS_HM2_VLOW_MOD_M0.85_0.98_eta0.12_0.25_ciIDW \
  --mach-min 0.85 \
  --mach-max 0.98 \
  --eta-min 0.12 \
  --eta-max 0.25 \
  --anchor-mach-values 0.85,0.90,0.94,0.98 \
  --anchor-eta-values 0.12,0.15,0.18,0.215,0.25 \
  --ymax 160 \
  --central-ymax 40 \
  --epochs 30000 \
  --device cuda
