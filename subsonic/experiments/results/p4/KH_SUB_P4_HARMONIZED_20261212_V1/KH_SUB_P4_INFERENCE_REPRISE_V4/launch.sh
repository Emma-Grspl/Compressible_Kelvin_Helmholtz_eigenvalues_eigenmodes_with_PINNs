#!/usr/bin/env bash
# ONE independent, resume-safe Slurm job: no afterok chain and no work source extraction.
set -euo pipefail
: "${WORK:?WORK missing}"; : "${SCRATCH:?SCRATCH missing}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$WORK/KH_SUBSONIC"
OUT="$ROOT/02_P4/P4_DIRECT_MODAL_COMMON_FINAL_V1_20261211"
ARCH="$SCRATCH/KH_SUBSONIC_P4_STAGE_20261211/P3_ALL17_ARTICLE_RETAINED_20261209.tar"
STAGE="$SCRATCH/KH_SUB_P4_INFERENCE_MINIMAL_20261211"
OVERLAY="$STAGE/overlay"
if [ ! -s "$ARCH" ];then echo "STOP: 26GB archive missing at $ARCH";exit 1;fi
if [ ! -f "$ROOT/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/REPORT.json" ];then echo "STOP: historical score missing";exit 1;fi
if [ ! -f "$ROOT/02_P4/P4_REFERENCE_FIXEDROOT_EXTEND_V1_20261211/FULL/DERIVED_REFERENCE_FULLGRID_890.npz" ];then echo "STOP: derived reference missing";exit 1;fi
if squeue -h -j 1700843 2>/dev/null | grep -q .;then
 echo 'STOP: old V3 staging job is still running; no concurrent staging';exit 1
fi
PY="$(python3 -c 'import numpy,scipy,torch,sys; print(sys.executable)')"
mkdir -p "$OUT/logs"
JOBFILE="$OUT/JOBS_INFERENCE_REPRISE_V4.txt"
if [ -f "$JOBFILE" ];then
 JOB="$(sed -n 's/^JOB=//p' "$JOBFILE" | head -1)"
 if [ -n "$JOB" ] && squeue -h -j "$JOB" 2>/dev/null | grep -q .;then
  echo "ALREADY_SUBMITTED_AND_ACTIVE job=$JOB";exit 0
 fi
 echo "Previous V4 submission: $JOB (not active). Reusing completed outputs."
fi
JOB="$(sbatch --parsable --account=fdb@cpu --job-name=KH_PINN_18K_ALL \
 --cpus-per-task=2 --time=08:00:00 \
 --output="$OUT/logs/%j.all_v4.out" --error="$OUT/logs/%j.all_v4.err" \
 --export="ALL,KH_PY=$PY,KH_WORK=$WORK,KH_ARCH=$ARCH,KH_HERE=$HERE,KH_OUT=$OUT,KH_ROOT=$ROOT,KH_STAGE=$STAGE,KH_OVERLAY=$OVERLAY" \
 "$HERE/run_job.sh")"
JOB="${JOB%%;*}"
printf 'JOB=%s\nPYTHON=%s\nARCHIVE=%s\nSTAGE=%s\n' "$JOB" "$PY" "$ARCH" "$STAGE" > "$JOBFILE"
echo "SUBMITTED single resumable job: $JOB"
echo "LIVE LOG: $OUT/logs/$JOB.all_v4.out"
echo "ERROR LOG: $OUT/logs/$JOB.all_v4.err"
echo "RESULT: $OUT/DIRECT_COMMON241_CONSOLIDATED.json"
