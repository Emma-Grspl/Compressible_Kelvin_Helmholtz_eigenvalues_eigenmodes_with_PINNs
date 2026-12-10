#!/bin/bash
#SBATCH --job-name=LOWM_EXT_HIGH_EF
#SBATCH --output=slurm/log/%j_LOWM_EXT_HIGH_EVALFIX.out
#SBATCH --error=slurm/log/%j_LOWM_EXT_HIGH_EVALFIX.err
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

python scripts/dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha_etaaware.py \
  --output-dir assets/pinn_subsonic/local_atlas_ext_M005_098_eta005_098/seedGEP_pq2d_ATLAS_LOWM_EXT_HIGH_M0.05_0.10_eta0.55_0.65_ciIDW_EVALFIX \
  --mach-min 0.05 \
  --mach-max 0.1 \
  --eta-min 0.55 \
  --eta-max 0.65 \
  --anchor-mach-values 0.05,0.0667,0.0833,0.10 \
  --anchor-eta-values 0.55,0.575,0.60,0.625,0.65 \
  --eval-mach-values 0.05,0.0667,0.0833,0.10 \
  --eval-eta-values 0.575,0.600,0.625 \
  --ymax 30 \
  --central-ymax 8 \
  --epochs 25000 \
  --device cuda
