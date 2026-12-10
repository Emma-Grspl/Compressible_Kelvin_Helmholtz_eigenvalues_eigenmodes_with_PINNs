#!/usr/bin/env bash
#SBATCH --job-name=kh_restore_search
#SBATCH --partition=prepost
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=kh_restore_search_%j.out
#SBATCH --error=kh_restore_search_%j.err
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
TARGETS="${1:-${SCRIPT_DIR}/RESTORE_TARGETS.csv}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUTDIR="${2:-${WORK:?WORK is not set}/KH_SUBSONIC_RESTORE_SEARCH_${STAMP}}"

if [[ -n "${SLURM_JOB_PARTITION:-}" && "${SLURM_JOB_PARTITION}" != "prepost" ]]; then
  echo "ERROR: STORE search requires the prepost partition; current=${SLURM_JOB_PARTITION}" >&2
  exit 64
fi
[[ -f "$TARGETS" ]] || { echo "ERROR: missing targets CSV: $TARGETS" >&2; exit 66; }
[[ ! -e "$OUTDIR" ]] || { echo "ERROR: output already exists: $OUTDIR" >&2; exit 73; }
mkdir -m 700 -- "$OUTDIR"

export PYTHONDONTWRITEBYTECODE=1
python3 "${SCRIPT_DIR}/hpc_search.py" --targets "$TARGETS" --output-dir "$OUTDIR"
echo "Search report: $OUTDIR"
