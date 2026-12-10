#!/bin/bash
#SBATCH --job-name=KH_FR05
#SBATCH --output=slurm/log/%j_KH_FR05.out
#SBATCH --error=slurm/log/%j_KH_FR05.err
#SBATCH --time=20:00:00
#SBATCH --partition=gpu_p13
#SBATCH -A fdb@v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd $WORK/These_PINN_KH_RT
set +H

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "===== FULLRECT CHART ====="
echo "chart_id=LMEDGE_NEUTRAL1"
echo "output_dir=assets/pinn_subsonic/local_atlas_ext_fullrect_M002_098_eta002_098/seedGEP_pq2d_FULLRECT_LMEDGE_NEUTRAL1_ciIDW_EVALFIX"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unknown}"
echo "=========================="

python scripts/dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha_etaaware.py \
  --output-dir assets/pinn_subsonic/local_atlas_ext_fullrect_M002_098_eta002_098/seedGEP_pq2d_FULLRECT_LMEDGE_NEUTRAL1_ciIDW_EVALFIX \
  --mach-min 0.02 \
  --mach-max 0.06 \
  --eta-min 0.65 \
  --eta-max 0.8 \
  --anchor-mach-values 0.02,0.03,0.04,0.05,0.06 \
  --anchor-eta-values 0.65,0.6875,0.725,0.7625,0.80 \
  --eval-mach-values 0.025,0.035,0.045,0.055 \
  --eval-eta-values 0.66875,0.70625,0.74375,0.78125 \
  --ymax 35 \
  --central-ymax 9 \
  --epochs 40000 \
  --device cuda
