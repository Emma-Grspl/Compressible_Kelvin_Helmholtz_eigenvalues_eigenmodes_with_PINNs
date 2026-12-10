#!/bin/bash
#SBATCH --job-name=KH_N76_MODAL_AUDIT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00

module purge
module load pytorch-gpu/py3/2.1.1

ROOT="$WORK/KH_SUP_REF2000_V1"
REPO="$WORK/These_PINN_KH_RT"
KIT="$ROOT/atlas_n76_baseline_modal_audit_v1"
ATLAS="$ROOT/atlas_n76_fullc_refresh_v2/payload"
RECON="$ROOT/atlas_n76_anchors_rebuild_v2"

CHARTS=(C00 C01 C02 C10 C11 C12 C20 C21 C22 C30 C31 C32)
INDEX=${SLURM_ARRAY_TASK_ID:?Missing array index}
CHART=${CHARTS[$INDEX]:-}

if [ -z "$CHART" ]; then
    echo "[ERROR] Chart index invalid: $INDEX" >&2
    exit 2
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4

cd "$REPO" || exit 1
python -B "$KIT/scripts/audit_baseline_modal_n76_v1.py" \
    --repo "$REPO" --atlas "$ATLAS" --recon "$RECON" \
    --out "$KIT/results" --cpus 4 --chart "$CHART"
