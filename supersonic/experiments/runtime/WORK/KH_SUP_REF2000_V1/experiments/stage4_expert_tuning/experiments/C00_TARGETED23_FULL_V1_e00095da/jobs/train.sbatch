#!/bin/bash
#SBATCH --job-name=C00_TARG23
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --time=16:00:00
#SBATCH --array=0-1%2
set -euo pipefail
module load pytorch-gpu/py3/2.1.1
cd "$BASE/code"
export PYTHONPATH="$OUT/code:$BASE/code:${PYTHONPATH:-}"
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10
case "$SLURM_ARRAY_TASK_ID" in
  0) ARM=BASE15 ;;
  1) ARM=TARGETED23 ;;
  *) echo 'Invalid array index'; exit 2 ;;
esac
python3 - <<'PY'
import importlib,os
from pathlib import Path
p=importlib.import_module('c00_modal_supervision_115_target23_v1')
assert Path(p.__file__).resolve()==(Path(os.environ['OUT'])/'code/c00_modal_supervision_115_target23_v1.py').resolve()
print('C00_MODAL_IMPORT=PASS',flush=True)
PY
printf 'ARM=%s GPU=%s\n' "$ARM" "${CUDA_VISIBLE_DEVICES:-none}"
python3 "$OUT/code/c00_train_target23_full_v1.py" \
 --config "$OUT/inputs/$ARM.json" --output-dir "$OUT/runs/$ARM" \
 --device cuda --prefit-steps 2000 --modal-steps 4000 --joint-steps 4000 \
 --spectral-lr 2e-4 --modal-lr 1e-4 \
 --joint-spectral-lr 5e-5 --joint-modal-lr 5e-5 \
 --n-interior 1024 --n-boundary 96 --print-every 500
