#!/bin/bash
#SBATCH -A fdb@v100
#SBATCH --job-name=KH_JOINT_CI
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: sbatch $0 INITIAL_CHECKPOINT OUTPUT_DIR [EXTRA_TRAINER_ARGS...]"
    exit 2
fi

INITIAL_CHECKPOINT="$1"
OUTPUT_DIR="$2"
shift 2

cd "${WORK:?WORK is not set}/These_PINN_KH_RT"
mkdir -p logs "$OUTPUT_DIR"

module purge
module load pytorch-gpu/py3/2.1.1

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

srun python -u scripts/dev/train_subsonic_joint_spectral_modal_chart.py \
    --init-checkpoint "$INITIAL_CHECKPOINT" \
    --output-dir "$OUTPUT_DIR" \
    --device cuda \
    --field-family auto \
    --field-lr 5e-5 \
    --ci-lr 2e-4 \
    --ci-prefit-steps 3000 \
    --w-ci 1000 \
    "$@"
