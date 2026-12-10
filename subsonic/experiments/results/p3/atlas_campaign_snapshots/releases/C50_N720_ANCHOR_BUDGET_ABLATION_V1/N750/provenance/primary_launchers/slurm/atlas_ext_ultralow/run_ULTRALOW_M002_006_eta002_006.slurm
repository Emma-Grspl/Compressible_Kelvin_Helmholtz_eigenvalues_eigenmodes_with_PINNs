#!/bin/bash
#SBATCH --job-name=KH_ULOW_002
#SBATCH --output=slurm/log/%j_KH_ULOW_002.out
#SBATCH --error=slurm/log/%j_KH_ULOW_002.err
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
  --output-dir assets/pinn_subsonic/local_atlas_ext_M002_006_eta002_006/seedGEP_pQscaled2d_ULTRALOW_M002_006_eta002_006_ciIDW \
  --mach-min 0.02 \
  --mach-max 0.06 \
  --eta-min 0.02 \
  --eta-max 0.06 \
  --anchor-mach-values 0.02,0.03,0.04,0.05,0.06 \
  --anchor-eta-values 0.02,0.03,0.04,0.05,0.06 \
  --eval-mach-values 0.025,0.035,0.045,0.055 \
  --eval-eta-values 0.025,0.035,0.045,0.055 \
  --ymax 300 \
  --central-ymax 75 \
  --epochs 45000 \
  --device cuda
