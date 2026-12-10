#!/bin/bash
#SBATCH --job-name=KH_P1_2D_V6
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --hint=nomultithread
# Jean Zay CPU: no --mem or --mem-per-cpu
set -uo pipefail
ROOT="${WORK:-/lustre/fswork/projects/rech/fdb/usv13rn}/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"
V5="$ROOT/p1_robust_reaudit_v5"
V6="$ROOT/p1_complex_seeds_v6"
module purge
module load pytorch-gpu/py3/2.1.1
rc=$?
if [ "$rc" -ne 0 ]; then echo "[ERROR] Python module unavailable" >&2; exit "$rc"; fi
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$P1/code"
cd "$P1/code" || { echo "[ERROR] P1/code unavailable" >&2; exit 4; }
python "$V6/scripts/kh_sup_p1_complex_seeds_v6.py" --p1 "$P1" --v5 "$V5" --out "$V6" --task-index "${SLURM_ARRAY_TASK_ID:?}"
rc=$?
echo "[P1 V6] task=${SLURM_ARRAY_TASK_ID} rc=$rc"
exit "$rc"
