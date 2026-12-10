#!/bin/bash
#SBATCH --job-name=C00_T23_RPT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:50:00
set -euo pipefail
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python3 "$HOME/report_c00_target23_full_v1.py" --out "$OUT"
