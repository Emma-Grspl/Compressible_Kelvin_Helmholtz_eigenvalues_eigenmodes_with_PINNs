#!/bin/bash
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --array=0-49
#SBATCH --job-name=R720s3456_primary
#SBATCH --open-mode=append
set -euo pipefail
: "${BASELINE_DIR:?Absolute installation directory required}"
: "${CAMPAIGN_ID:?Campaign required}"
cd "$BASELINE_DIR"
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1
python scripts/preflight.py
srun python -u scripts/train_primary.py --campaign "$CAMPAIGN_ID" --chart "$SLURM_ARRAY_TASK_ID" --device cuda
