#!/bin/bash
#SBATCH --job-name=C01L127_GPU
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=16:00:00
#SBATCH --array=0-1%2
#SBATCH --output=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_TRAIN127_V1_DCVX5MVI/logs/train_%A_%a.out
#SBATCH --error=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_TRAIN127_V1_DCVX5MVI/logs/train_%A_%a.err
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
cd '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4_AB_ANCHOR_DENSITY_V1/payload/code'
export PYTHONPATH='/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_TRAIN127_V1_DCVX5MVI/code:/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4_AB_ANCHOR_DENSITY_V1/payload/code':${PYTHONPATH:-}
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]];then ARM=LOW;elif [[ "$SLURM_ARRAY_TASK_ID" == 1 ]];then ARM=HIGH;else echo 'Unexpected array index';exit 2;fi
python -B - <<'PY'
import c01_modal_supervision_127_local_v1 as mod
from pathlib import Path
assert Path(mod.__file__).resolve()==Path('/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_TRAIN127_V1_DCVX5MVI/code/c01_modal_supervision_127_local_v1.py').resolve()
print('VERSIONED_MODAL_LOADER_127_IMPORT_PASS',flush=True)
PY
python -B '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_TRAIN127_V1_DCVX5MVI/code/c01_train_local127_v1.py'  --config '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_TRAIN127_V1_DCVX5MVI/inputs/'$ARM'.json' --output-dir '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_LOCAL12_TRAIN127_V1_DCVX5MVI/runs/'$ARM  --device cuda --prefit-steps 2000 --modal-steps 4000 --joint-steps 4000  --spectral-lr 2e-4 --modal-lr 1e-4  --joint-spectral-lr 5e-5 --joint-modal-lr 5e-5  --n-interior 1024 --n-boundary 96 --print-every 500
