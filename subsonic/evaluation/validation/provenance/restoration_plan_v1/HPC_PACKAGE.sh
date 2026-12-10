#!/usr/bin/env bash
#SBATCH --job-name=kh_restore_package
#SBATCH --partition=prepost
#SBATCH --time=00:30:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=kh_restore_package_%j.out
#SBATCH --error=kh_restore_package_%j.err
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
TARGETS="${1:-${SCRIPT_DIR}/RESTORE_TARGETS.csv}"
RESULTS="${2:?usage: HPC_PACKAGE.sh [targets.csv] SEARCH_RESULTS.csv [output_parent]}"
OUT_PARENT="${3:-${WORK:?WORK is not set}/KH_SUBSONIC_RESTORE_PACKAGES}"

if [[ -n "${SLURM_JOB_PARTITION:-}" && "${SLURM_JOB_PARTITION}" != "prepost" ]]; then
  echo "ERROR: packaging STORE candidates requires prepost; current=${SLURM_JOB_PARTITION}" >&2
  exit 64
fi
[[ -f "$TARGETS" && -f "$RESULTS" ]] || { echo "ERROR: targets/results CSV missing" >&2; exit 66; }
mkdir -p -m 700 -- "$OUT_PARENT"
export PYTHONDONTWRITEBYTECODE=1
python3 "${SCRIPT_DIR}/hpc_package.py" --targets "$TARGETS" --search-results "$RESULTS" --output-parent "$OUT_PARENT"
