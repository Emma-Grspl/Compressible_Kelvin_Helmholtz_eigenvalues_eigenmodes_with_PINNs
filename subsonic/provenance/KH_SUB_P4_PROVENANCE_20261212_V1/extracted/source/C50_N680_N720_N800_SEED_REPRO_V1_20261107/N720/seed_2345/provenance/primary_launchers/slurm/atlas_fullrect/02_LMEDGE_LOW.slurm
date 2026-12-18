#!/bin/bash
#SBATCH --job-name=KH_FR02
#SBATCH --output=slurm/log/%j_KH_FR02.out
#SBATCH --error=slurm/log/%j_KH_FR02.err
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
echo "chart_id=LMEDGE_LOW"
echo "output_dir=assets/pinn_subsonic/local_atlas_ext_fullrect_M002_098_eta002_098/seedGEP_pq2d_FULLRECT_LMEDGE_LOW_ciIDW_EVALFIX"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unknown}"
echo "=========================="

python scripts/dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha_etaaware.py \
  --output-dir assets/pinn_subsonic/local_atlas_ext_fullrect_M002_098_eta002_098/seedGEP_pq2d_FULLRECT_LMEDGE_LOW_ciIDW_EVALFIX \
  --mach-min 0.02 \
  --mach-max 0.06 \
  --eta-min 0.12 \
  --eta-max 0.4 \
  --anchor-mach-values 0.02,0.03,0.04,0.05,0.06 \
  --anchor-eta-values 0.12,0.19,0.26,0.33,0.40 \
  --eval-mach-values 0.025,0.035,0.045,0.055 \
  --eval-eta-values 0.155,0.225,0.295,0.365 \
  --ymax 100 \
  --central-ymax 25 \
  --epochs 40000 \
  --device cuda
