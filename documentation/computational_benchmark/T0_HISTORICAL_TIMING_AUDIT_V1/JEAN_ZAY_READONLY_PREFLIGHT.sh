#!/usr/bin/env bash
set -euo pipefail

# Read-only Jean Zay preflight for T1/T2. It creates no file and submits no job.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ARTICLE_KH_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd -P)"
FAILURES=0

check_file() {
  local rel="$1"
  local expected="$2"
  local path="${ARTICLE_KH_ROOT}/${rel}"
  if [[ ! -f "$path" ]]; then
    printf 'MISSING\t%s\n' "$path"
    FAILURES=$((FAILURES + 1))
    return
  fi
  local actual
  actual="$(sha256sum "$path" | awk '{print $1}')"
  if [[ "$actual" == "$expected" ]]; then
    printf 'HASH_OK\t%s\n' "$rel"
  else
    printf 'HASH_FAIL\t%s\texpected=%s\tactual=%s\n' "$rel" "$expected" "$actual"
    FAILURES=$((FAILURES + 1))
  fi
}

printf 'T0_READONLY_PREFLIGHT\n'
printf 'ROOT\t%s\n' "$ARTICLE_KH_ROOT"
printf 'HOST\t%s\n' "$(hostname)"
printf 'KERNEL\t%s\n' "$(uname -sr)"
printf 'DATE_UTC\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"

if command -v lscpu >/dev/null 2>&1; then
  lscpu | awk -F: '/^(Architecture|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|Model name)/ {gsub(/^[ \t]+/,"",$2); print "CPU\t" $1 "=" $2}'
else
  printf 'CPU\tlscpu unavailable\n'
fi

if command -v python3 >/dev/null 2>&1; then
  printf 'PYTHON\t'
  python3 --version
  for pkg in numpy scipy torch; do
    if python3 -m pip show "$pkg" >/dev/null 2>&1; then
      python3 -m pip show "$pkg" | awk -v p="$pkg" -F': ' '$1=="Version" {print "PACKAGE\t" p "=" $2}'
    else
      printf 'PACKAGE_MISSING\t%s\n' "$pkg"
      FAILURES=$((FAILURES + 1))
    fi
  done
else
  printf 'PYTHON_MISSING\n'
  FAILURES=$((FAILURES + 1))
fi

check_file 'subsonic/experiments/results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/PINN_DIRECT_TIMING_V1_20261110/LATENCY_BY_POINT.csv' '3e81e1730f0f72a0716f6c7258b1359c8e98a9235d5162565db2110d319d462f'
check_file 'subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/PINN_SEEDED_SHOOTING_BY_POINT.csv' 'e7fc9f68dc42b50667dea956c3b2f9679d9a05a9865eb7c8040ce06b325c4e6c'
check_file 'subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/RANDOM_SEEDED_SHOOTING_BY_POINT.csv' '555e596e0e9bd8a9b1cd65f48cdd103ee492621a6eafd0e485345713702d460f'
check_file 'subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211/02_MODAL_COMMON/COMMON_MODE_METRICS_24000.csv' '83a38c1bad505d62c1ec576f8bc8554d6197f0ed626afd45999845c7763d98c7'
check_file 'supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/DIRECT_TIMING_V1/ALL_POINTWISE_6000.csv' '2d0c3963624ccb5cd17ea6ca1a8a9eb033653b45ab8070bac87820c6538ea7fa'
check_file 'supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv' 'e92b80bc2ff3454d76703426ecbcf14151299fa1829e4416790b0b52b3aea59d'

for rel in \
  'documentation/cross_regime_audit/MISSING_CANONICAL_CHECKPOINTS.csv' \
  'supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/MODEL_REGISTRY.csv' \
  'supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/TIMING_PLAN.json' \
  'supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/ROOT_PLAN.json' \
  'supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/MODAL_PLAN.json'; do
  if [[ -f "${ARTICLE_KH_ROOT}/${rel}" ]]; then
    printf 'PRESENT\t%s\n' "$rel"
  else
    printf 'MISSING\t%s\n' "$rel"
    FAILURES=$((FAILURES + 1))
  fi
done

if [[ -f "${ARTICLE_KH_ROOT}/documentation/cross_regime_audit/MISSING_CANONICAL_CHECKPOINTS.csv" ]]; then
  ARTICLE_KH_ROOT="$ARTICLE_KH_ROOT" python3 - <<'PY'
import csv
import hashlib
import os
from pathlib import Path

root = Path(os.environ["ARTICLE_KH_ROOT"])
inventory = root / "documentation/cross_regime_audit/MISSING_CANONICAL_CHECKPOINTS.csv"
total = 0
present = 0
hash_ok = 0
with inventory.open(newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        total += 1
        raw = row.get("verified_local_path", "").strip()
        expected = row.get("expected_checkpoint_sha256", "").strip().lower()
        if not raw:
            continue
        path = Path(raw)
        if not path.is_file() and raw.startswith("/"):
            parts = raw.split("/ARTICLE_KH/", 1)
            if len(parts) == 2:
                path = root / parts[1]
        if not path.is_file():
            continue
        present += 1
        h = hashlib.sha256()
        with path.open("rb") as g:
            for block in iter(lambda: g.read(1024 * 1024), b""):
                h.update(block)
        if expected and h.hexdigest() == expected:
            hash_ok += 1
print(f"SUB_CHECKPOINTS\ttotal={total}\tpresent={present}\thash_ok={hash_ok}")
if total != 450 or present != total or hash_ok != total:
    raise SystemExit(4)
PY
fi

if [[ -f "${ARTICLE_KH_ROOT}/supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/MODEL_REGISTRY.csv" ]]; then
  ARTICLE_KH_ROOT="$ARTICLE_KH_ROOT" python3 - <<'PY'
import csv
import hashlib
import os
from pathlib import Path

root = Path(os.environ["ARTICLE_KH_ROOT"])
registry = root / "supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/MODEL_REGISTRY.csv"
rows = list(csv.DictReader(registry.open(newline="", encoding="utf-8-sig")))
present = 0
hash_ok = 0
for row in rows:
    raw = row.get("checkpoint_path", "").strip()
    expected = row.get("checkpoint_sha256", "").strip().lower()
    path = registry.parent / raw
    if not path.is_file():
        continue
    present += 1
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if expected and h.hexdigest() == expected:
        hash_ok += 1
print(f"SUP_CHECKPOINTS\ttotal={len(rows)}\tpresent={present}\thash_ok={hash_ok}")
if not rows or present != len(rows) or hash_ok != len(rows):
    raise SystemExit(5)
PY
fi

for path in \
  '/lustre/fshomisc/scratch/fdb/commun/KH_PINN_SUPERSONIC/benchmarks/shooting/PIPELINE/kh_nearest_shooting_v2.py'; do
  if [[ -e "$path" ]]; then
    printf 'EXTERNAL_PRESENT\t%s\n' "$path"
  else
    printf 'EXTERNAL_MISSING_OR_DIFFERENT_SITE\t%s\n' "$path"
  fi
done

printf 'THREAD_ENV\tOMP=%s\tMKL=%s\tOPENBLAS=%s\tNUMEXPR=%s\n' \
  "${OMP_NUM_THREADS:-UNSET}" "${MKL_NUM_THREADS:-UNSET}" \
  "${OPENBLAS_NUM_THREADS:-UNSET}" "${NUMEXPR_NUM_THREADS:-UNSET}"

if [[ "$FAILURES" -eq 0 ]]; then
  printf 'PREFLIGHT_RESULT\tPASS\n'
else
  printf 'PREFLIGHT_RESULT\tFAIL\tcount=%s\n' "$FAILURES"
  exit 1
fi
