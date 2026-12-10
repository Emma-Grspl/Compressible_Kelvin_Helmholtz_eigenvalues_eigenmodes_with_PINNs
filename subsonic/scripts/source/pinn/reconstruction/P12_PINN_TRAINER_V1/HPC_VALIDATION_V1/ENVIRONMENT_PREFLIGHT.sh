#!/bin/bash
set -euo pipefail

MODE="${1:---environment-only}"
VALIDATION_ROOT="/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1"
PACKAGE_ROOT="${VALIDATION_ROOT}/package/KH_ARTICLE_SUBSONIC"
RECONSTRUCTION_ROOT="${PACKAGE_ROOT}/src/pinn/reconstruction/P12_PINN_TRAINER_V1"
MANIFEST="${RECONSTRUCTION_ROOT}/HPC_VALIDATION_V1/CHECKPOINT_LOCATIONS.csv"
OUTPUT_ROOT="${P12_PREFLIGHT_OUTPUT:-${VALIDATION_ROOT}/preflight_v1}"
CHECKPOINT_STAGING="${VALIDATION_ROOT}/checkpoint_staging"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || true)}"

case "${MODE}" in
  --environment-only|--locate-checkpoints|--stage-checkpoints) ;;
  *) echo "Usage: $0 [--environment-only|--locate-checkpoints|--stage-checkpoints]" >&2; exit 2 ;;
esac

test -n "${PYTHON_BIN}" || { echo "PYTHON_BIN is empty" >&2; exit 2; }
test -x "${PYTHON_BIN}" || { echo "PYTHON_BIN is not executable: ${PYTHON_BIN}" >&2; exit 2; }
test -d "${RECONSTRUCTION_ROOT}" || { echo "Missing package: ${RECONSTRUCTION_ROOT}" >&2; exit 2; }
mkdir -p "${OUTPUT_ROOT}"

{
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "hostname=$(hostname)"
  echo "slurm_partition=${SLURM_JOB_PARTITION:-NONE}"
  echo "python_bin=${PYTHON_BIN}"
  echo "package_root=${PACKAGE_ROOT}"
  env -u PYTHONPATH "${PYTHON_BIN}" - "${RECONSTRUCTION_ROOT}" <<'PY'
from __future__ import annotations
import importlib
import platform
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path[:] = [str(root)] + [p for p in sys.path if p]
print(f"python_version={platform.python_version()}")
print(f"python_executable={sys.executable}")
for name in ("numpy", "pandas", "scipy", "torch"):
    module = importlib.import_module(name)
    print(f"{name}_version={getattr(module, '__version__', 'UNKNOWN')}")
import torch
print(f"torch_cuda_available={torch.cuda.is_available()}")
print(f"torch_cuda_version={torch.version.cuda}")
print(f"torch_device_count={torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"torch_device_0={torch.cuda.get_device_name(0)}")
model = importlib.import_module("kh_subsonic_pinn")
trainer = importlib.import_module("kh_subsonic_trainer")
for label, module in (("model", model), ("trainer", trainer)):
    origin = Path(module.__file__).resolve()
    print(f"{label}_module={origin}")
    if root not in origin.parents:
        raise SystemExit(f"FOREIGN_IMPORT:{label}:{origin}")
    if "KH_SUBSONIC_ARTICLE_WORKING" in str(origin) or "These_PINN_KH_RT" in str(origin):
        raise SystemExit(f"DIVERGENT_HISTORICAL_IMPORT:{label}:{origin}")
print("controlled_imports=PASS")
PY
} | tee "${OUTPUT_ROOT}/environment_preflight.txt"

if [[ "${MODE}" == "--environment-only" ]]; then
  exit 0
fi

test -f "${MANIFEST}" || { echo "Missing manifest: ${MANIFEST}" >&2; exit 2; }
if [[ "${SLURM_JOB_PARTITION:-}" == "cpu_p1" ]]; then
  echo "STORE search is forbidden from cpu_p1; use prepost." >&2
  exit 2
fi

export P12_MANIFEST="${MANIFEST}"
export P12_RESOLUTION="${OUTPUT_ROOT}/CHECKPOINT_RESOLUTION.csv"
export P12_STAGE_MODE="${MODE}"
export P12_CHECKPOINT_STAGING="${CHECKPOINT_STAGING}"
"${PYTHON_BIN}" - <<'PY'
from __future__ import annotations
import csv
import hashlib
import os
from pathlib import Path
import shutil
import sys

manifest = Path(os.environ["P12_MANIFEST"])
resolution = Path(os.environ["P12_RESOLUTION"])
stage_mode = os.environ["P12_STAGE_MODE"] == "--stage-checkpoints"
staging = Path(os.environ["P12_CHECKPOINT_STAGING"])
store = os.environ.get("STORE")
store_roots = []
if store:
    store_path = Path(store)
    store_roots = [
        store_path / "These_PINN_KH_RT_ARCHIVE/subsonic_old_article_20261007",
        store_path / "These_PINN_KH_RT_ARCHIVES/subsonic",
    ]

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

rows = list(csv.DictReader(manifest.open(newline="", encoding="utf-8")))
out = []
failures = []
if stage_mode:
    staging.mkdir(parents=True, exist_ok=True)
for row in rows:
    rel = Path(row["historical_relative_path"])
    candidates = [Path(row["work_absolute_path"])]
    for root in store_roots:
        candidates.append(root / rel)
        parts = rel.parts
        if parts and parts[0] == "These_PINN_KH_RT":
            candidates.append(root / Path(*parts[1:]))
    seen = set()
    checked = []
    exact = []
    for candidate in candidates:
        candidate = Path(os.path.normpath(str(candidate)))
        if str(candidate) in seen:
            continue
        seen.add(str(candidate))
        if not candidate.is_file():
            checked.append(f"{candidate}:ABSENT")
            continue
        size = candidate.stat().st_size
        got = sha256(candidate)
        status = "EXACT" if size == int(row["expected_size_bytes"]) and got == row["expected_sha256"] else "DIVERGENT"
        checked.append(f"{candidate}:{status}:size={size}:sha256={got}")
        if status == "EXACT":
            exact.append(candidate)
    chosen = exact[0] if exact else None
    staged = ""
    status = "EXACT_SOURCE" if chosen else "NOT_FOUND_OR_DIVERGENT"
    if chosen and stage_mode:
        target = staging / f'{row["requirement_id"]}.pt'
        if target.exists():
            if target.stat().st_size != int(row["expected_size_bytes"]) or sha256(target) != row["expected_sha256"]:
                raise SystemExit(f"STAGING_COLLISION:{target}")
        else:
            shutil.copy2(chosen, target)
            target.chmod(0o444)
        if target.stat().st_size != int(row["expected_size_bytes"]) or sha256(target) != row["expected_sha256"]:
            raise SystemExit(f"STAGING_VERIFY_FAILED:{target}")
        staged = str(target)
        status = "STAGED_EXACT"
    if not chosen:
        failures.append(row["requirement_id"])
    out.append({
        "requirement_id": row["requirement_id"],
        "status": status,
        "chosen_source": "" if chosen is None else str(chosen),
        "staged_path": staged,
        "expected_size_bytes": row["expected_size_bytes"],
        "expected_sha256": row["expected_sha256"],
        "checked_exact_candidates": " | ".join(checked),
    })
with resolution.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(out[0]))
    writer.writeheader(); writer.writerows(out)
print(resolution)
if failures:
    print("UNRESOLVED:" + ",".join(failures), file=sys.stderr)
    raise SystemExit(1)
PY
