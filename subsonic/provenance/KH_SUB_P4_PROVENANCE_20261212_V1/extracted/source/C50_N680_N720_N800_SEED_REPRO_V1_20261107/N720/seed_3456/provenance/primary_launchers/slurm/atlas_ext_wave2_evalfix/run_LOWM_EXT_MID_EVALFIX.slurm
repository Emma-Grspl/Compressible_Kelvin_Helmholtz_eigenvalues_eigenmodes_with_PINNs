#!/bin/bash
#SBATCH --job-name=LOWM_EXT_MID_EF
#SBATCH --output=slurm/log/%j_LOWM_EXT_MID_EVALFIX.out
#SBATCH --error=slurm/log/%j_LOWM_EXT_MID_EVALFIX.err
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
  --output-dir assets/pinn_subsonic/local_atlas_ext_M005_098_eta005_098/seedGEP_pq2d_ATLAS_LOWM_EXT_MID_M0.05_0.10_eta0.35_0.55_ciIDW_EVALFIX \
  --mach-min 0.05 \
  --mach-max 0.1 \
  --eta-min 0.35 \
  --eta-max 0.55 \
  --anchor-mach-values 0.05,0.0667,0.0833,0.10 \
  --anchor-eta-values 0.35,0.40,0.45,0.50,0.55 \
  --eval-mach-values 0.05,0.0667,0.0833,0.10 \
  --eval-eta-values 0.375,0.425,0.475,0.525 \
  --ymax 80 \
  --central-ymax 20 \
  --epochs 25000 \
  --device cuda
