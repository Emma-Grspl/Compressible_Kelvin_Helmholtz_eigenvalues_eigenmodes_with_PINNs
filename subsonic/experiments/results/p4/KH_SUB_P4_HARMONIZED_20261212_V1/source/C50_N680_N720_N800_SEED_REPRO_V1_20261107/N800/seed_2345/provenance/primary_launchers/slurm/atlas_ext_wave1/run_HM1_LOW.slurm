#!/bin/bash
#SBATCH --job-name=HM1_LOW
#SBATCH --output=slurm/log/%j_HM1_LOW.out
#SBATCH --error=slurm/log/%j_HM1_LOW.err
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
  --output-dir assets/pinn_subsonic/local_atlas_ext_M005_098_eta005_098/seedGEP_pq2d_ATLAS_HM1_LOW_M0.70_0.85_eta0.25_0.40_ciIDW \
  --mach-min 0.7 \
  --mach-max 0.85 \
  --eta-min 0.25 \
  --eta-max 0.4 \
  --anchor-mach-values 0.70,0.75,0.80,0.85 \
  --anchor-eta-values 0.25,0.30,0.35,0.40 \
  --ymax 80 \
  --central-ymax 20 \
  --epochs 25000 \
  --device cuda
