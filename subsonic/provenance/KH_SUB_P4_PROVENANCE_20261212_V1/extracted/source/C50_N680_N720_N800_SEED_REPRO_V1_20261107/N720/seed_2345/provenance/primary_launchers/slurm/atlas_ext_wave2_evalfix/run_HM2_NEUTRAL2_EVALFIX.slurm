#!/bin/bash
#SBATCH --job-name=HM2_NEUTRAL2_EF
#SBATCH --output=slurm/log/%j_HM2_NEUTRAL2_EVALFIX.out
#SBATCH --error=slurm/log/%j_HM2_NEUTRAL2_EVALFIX.err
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
  --output-dir assets/pinn_subsonic/local_atlas_ext_M005_098_eta005_098/seedGEP_pq2d_ATLAS_HM2_NEUTRAL2_M0.85_0.98_eta0.80_0.92_ciIDW_EVALFIX \
  --mach-min 0.85 \
  --mach-max 0.98 \
  --eta-min 0.8 \
  --eta-max 0.92 \
  --anchor-mach-values 0.85,0.90,0.94,0.98 \
  --anchor-eta-values 0.80,0.83,0.86,0.89,0.92 \
  --eval-mach-values 0.86,0.90,0.94,0.97 \
  --eval-eta-values 0.825,0.860,0.895 \
  --ymax 70 \
  --central-ymax 18 \
  --epochs 25000 \
  --device cuda
