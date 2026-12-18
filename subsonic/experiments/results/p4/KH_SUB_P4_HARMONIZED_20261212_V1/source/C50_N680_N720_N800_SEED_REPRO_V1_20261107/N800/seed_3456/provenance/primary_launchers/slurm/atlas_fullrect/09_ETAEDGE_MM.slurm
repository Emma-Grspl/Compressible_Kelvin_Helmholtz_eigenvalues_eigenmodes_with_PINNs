#!/bin/bash
#SBATCH --job-name=KH_FR09
#SBATCH --output=slurm/log/%j_KH_FR09.out
#SBATCH --error=slurm/log/%j_KH_FR09.err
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
echo "chart_id=ETAEDGE_MM"
echo "output_dir=assets/pinn_subsonic/local_atlas_ext_fullrect_M002_098_eta002_098/seedGEP_pQscaled2d_FULLRECT_ETAEDGE_MM_ciIDW_EVALFIX"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unknown}"
echo "=========================="

python scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py \
  --output-dir assets/pinn_subsonic/local_atlas_ext_fullrect_M002_098_eta002_098/seedGEP_pQscaled2d_FULLRECT_ETAEDGE_MM_ciIDW_EVALFIX \
  --mach-min 0.3 \
  --mach-max 0.7 \
  --eta-min 0.02 \
  --eta-max 0.06 \
  --anchor-mach-values 0.30,0.40,0.50,0.60,0.70 \
  --anchor-eta-values 0.02,0.03,0.04,0.05,0.06 \
  --eval-mach-values 0.35,0.45,0.55,0.65 \
  --eval-eta-values 0.025,0.035,0.045,0.055 \
  --ymax 450 \
  --central-ymax 110 \
  --epochs 45000 \
  --device cuda
