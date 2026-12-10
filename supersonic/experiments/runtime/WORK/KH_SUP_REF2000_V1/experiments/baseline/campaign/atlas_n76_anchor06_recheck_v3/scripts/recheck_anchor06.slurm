#!/bin/bash
#SBATCH --job-name=KH_N76_A06_V3
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1

module purge
module load pytorch-gpu/py3/2.1.1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ROOT="$WORK/KH_SUP_REF2000_V1"
cd "$ROOT/p1_calibration_v1/code" || exit 20
python "$ROOT/atlas_n76_anchor06_recheck_v3/scripts/recheck_anchor06.py" \
  --root "$ROOT" --out "$ROOT/atlas_n76_anchor06_recheck_v3/results" --run
