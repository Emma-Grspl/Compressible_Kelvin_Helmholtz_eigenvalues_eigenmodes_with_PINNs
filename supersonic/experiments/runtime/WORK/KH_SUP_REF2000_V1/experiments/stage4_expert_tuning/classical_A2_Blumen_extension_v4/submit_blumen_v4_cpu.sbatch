#!/bin/bash
#SBATCH --job-name=KH_Blumen_V4
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=19:50:00

# --output / --error sont fournis a sbatch par la commande de lancement.
# Aucun --mem, --mem-per-cpu, ou --mem-per-gpu (Jean Zay).

if [ -z "${V4_S4:-}" ] || [ -z "${V4_OUT:-}" ] || [ -z "${V4_SCRIPT:-}" ]; then
    echo '[STOP] V4_S4 / V4_OUT / V4_SCRIPT missing'; exit 10
fi
if [ ! -f "$V4_SCRIPT" ] || [ ! -f "$V4_OUT/00_INPUTS.json" ]; then
    echo '[STOP] V4 source or prepared input missing'; exit 11
fi

if ! module load pytorch-gpu/py3/2.1.1; then
    echo '[STOP] Unable to load historical Python environment'; exit 12
fi
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTHONUNBUFFERED=1

cd "$V4_S4" || exit 13
printf '[ENV] host=%s pwd=%s python=%s\n' "$(hostname)" "$PWD" "$(command -v python)"

python "$V4_SCRIPT" --s4 "$V4_S4" --out "$V4_OUT" --preflight
pref_rc=$?
if [ "$pref_rc" -ne 0 ]; then
    echo "[STOP] Preflight failed: $pref_rc"; exit "$pref_rc"
fi

python "$V4_SCRIPT" --s4 "$V4_S4" --out "$V4_OUT" --run-forward
forward_rc=$?
if [ "$forward_rc" -eq 0 ]; then
    python "$V4_SCRIPT" --s4 "$V4_S4" --out "$V4_OUT" --run-reverse
    reverse_rc=$?
else
    echo '[SKIP] Reverse not attempted: forward incomplete'
    reverse_rc=98
fi

python "$V4_SCRIPT" --s4 "$V4_S4" --out "$V4_OUT" --audit
audit_rc=$?
if [ -f "$V4_OUT/01_FORWARD.csv" ]; then
    python "$(dirname "$V4_SCRIPT")/blumen_v4_contour_audit.py" \
        --csv "$V4_OUT/01_FORWARD.csv" \
        --output "$V4_OUT/05_CONTOUR_AUDIT_INDEPENDENT.json"
    independent_rc=$?
else
    independent_rc=98
    echo '[SKIP] Independent contour audit: forward CSV missing'
fi
python "$V4_SCRIPT" --s4 "$V4_S4" --out "$V4_OUT" --seal
seal_rc=$?

printf '[V4 STATUS] forward_rc=%s reverse_rc=%s audit_rc=%s independent_rc=%s seal_rc=%s\n' \
    "$forward_rc" "$reverse_rc" "$audit_rc" "$independent_rc" "$seal_rc"
if [ "$forward_rc" -ne 0 ] || [ "$reverse_rc" -ne 0 ] || [ "$audit_rc" -ne 0 ] || [ "$independent_rc" -ne 0 ] || [ "$seal_rc" -ne 0 ]; then
    echo '[V4] Incomplete or mismatched: check JSON reports. No references changed.'
    exit 2
fi
echo '[V4] PASS: local numerical checks + digitized contour checks. Not global branch certificate.'
