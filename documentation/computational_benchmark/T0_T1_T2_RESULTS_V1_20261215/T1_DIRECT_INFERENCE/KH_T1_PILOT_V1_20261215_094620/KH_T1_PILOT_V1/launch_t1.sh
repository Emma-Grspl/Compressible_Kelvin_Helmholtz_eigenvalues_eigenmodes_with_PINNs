#!/usr/bin/env bash
set -euo pipefail
# Explicit user invocation submits ONLY the selected pilot; no automatic continuation.
REGIME="${1:?Usage: bash launch_t1.sh sub|sup RUN}"
RUN="${2:?Explicit new T1 run required}"
PKG=$(cd "$(dirname "$0")" && pwd)
: "${WORK:?WORK undefined}" "${SCRATCH:?SCRATCH undefined}"
[[ "$REGIME" == sub || "$REGIME" == sup ]]
[[ -d "$RUN" && "$RUN" == "$SCRATCH"/KH_T1_PILOT_V1_* ]]
[[ "$PKG" == "$RUN/KH_T1_PILOT_V1" ]]
test ! -e "$RUN/${REGIME}_JOBID.txt"
(cd "$PKG"; sha256sum -c SHA256SUMS)
PY=$(command -v python3)
"$PY" -B "$PKG/kh_t1_pilot.py" selftest
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export KH_T1_RUN="$RUN" KH_T1_PKG="$PKG" KH_T1_PY="$PY"
export KH_T1_OVERLAY="$SCRATCH/KH_SUB_P4_INFERENCE_MINIMAL_20261211/overlay"
export KH_T1_SUBROOT="$WORK/KH_SUBSONIC"
export KH_T1_SUPPACK="$RUN/SUP_INPUTS"
export KH_T1_SUPMODELROOT="${KH_T1_SUPMODELROOT:-$WORK/KH_SUP_ARTICLE_FINAL_20261208}"
export KH_T1_SUPREFROOT="${KH_T1_SUPREFROOT:-}"
if [[ "$REGIME" == sub ]]; then
  ARR=0-8%3
  test -d "$KH_T1_OVERLAY"
  test -f "$KH_T1_SUBROOT/02_P4/P4_DIRECT_MODAL_COMMON_FINAL_V1_20261211/DIRECT_COMMON241_CONSOLIDATED.json"
  "$PY" -B - "$PKG" "$KH_T1_OVERLAY" <<'PYCODE'
import ast,csv,sys
from pathlib import Path
pkg,overlay=map(Path,sys.argv[1:]);src=pkg/'inputs/direct_common_actual_loader.py'
tree=ast.parse(src.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_exact_source')
def check(ok,msg):
    if not ok:raise RuntimeError('STOP: '+str(msg))
ns={'Path':Path,'check':check};exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'),ns)
with (pkg/'inputs/T1_CONFIG_VERIFICATION.csv').open() as f: reg=list(csv.DictReader(f))
for n in (680,720,800):
    for seed in (1234,2345,3456):
        base,run,campaign=ns['get_exact_source'](overlay,n,seed);cfg=f'N{n}_seed{seed}'
        rr=[r for r in reg if r['regime']=='SUBSONIC' and r['atlas_or_configuration']==cfg]
        check(len(rr)==50,'configuration count '+cfg)
        for r in rr:check((base/'configs/experts'/f"{r['expert_or_parent']}.json").is_file(),'configuration missing '+cfg+'/'+r['expert_or_parent'])
        print('SUB_PATHS_PRESENT',cfg,'50/50; SHA verified in workers')
PYCODE
  for i in $(seq 0 8); do test ! -e "$RUN/PILOT/task_$i"; done
else
  ARR=9-11%3
  (cd "$KH_T1_SUPPACK"; sha256sum -c SHA256SUMS)
  for i in $(seq 9 11); do test ! -e "$RUN/PILOT/task_$i"; done
  "$PY" -B - "$PKG" "$KH_T1_SUPMODELROOT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);alternate=Path(sys.argv[2]);plan=json.loads((p/'inputs/TIMING_PLAN.json').read_text());missing=[]
for j in plan['jobs']:
    a,b=j['atlas'],j['parent'];c=Path(j['model']['checkpoint']['path']);d=alternate/'01_CHECKPOINTS'/a/b/'selected_checkpoint.pt'
    if not c.is_file() and not d.is_file():missing.append((a,b,str(c),str(d)))
print('SUP_CHECKPOINT_PATHS_PRESENT',51-len(missing),'/51; SHA verified in workers')
for x in missing:print('MISSING_CHECKPOINT',*x)
if missing:raise SystemExit('STOP: resolve missing paths without recreating models')
PY
fi
mkdir -p "$RUN/PILOT" "$RUN/logs"
JOB=$(sbatch --parsable --account=fdb@cpu --partition=cpu_p1 --array="$ARR" --cpus-per-task=1 --time=00:30:00 --job-name="KH_T1_${REGIME}" --export=ALL --output="$RUN/logs/${REGIME}_%A_%a.out" --error="$RUN/logs/${REGIME}_%A_%a.err" --wrap='
 set -eu
 exec "$KH_T1_PY" -u -B "$KH_T1_PKG/kh_t1_pilot.py" worker --phase pilot --repeats 7 --index "$SLURM_ARRAY_TASK_ID" --overlay "$KH_T1_OVERLAY" --subroot "$KH_T1_SUBROOT" --suppack "$KH_T1_SUPPACK" --supmodelroot "$KH_T1_SUPMODELROOT" --suprefroot "$KH_T1_SUPREFROOT" --out "$KH_T1_RUN/PILOT/task_$SLURM_ARRAY_TASK_ID"
')
JOB=${JOB%%;*}
( set -o noclobber; printf '%s\n' "$JOB" > "$RUN/${REGIME}_JOBID.txt" )
echo "T1_${REGIME}_PILOT_JOB=$JOB"
echo "T1_RUN=$RUN"
squeue -j "$JOB"
