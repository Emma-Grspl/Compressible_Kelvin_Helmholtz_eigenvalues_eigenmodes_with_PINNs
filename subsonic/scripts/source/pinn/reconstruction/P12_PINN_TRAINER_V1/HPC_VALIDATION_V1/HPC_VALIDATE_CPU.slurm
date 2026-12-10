#!/bin/bash
#SBATCH --job-name=p12val_cpu_v1
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/logs/cpu_%j.out
#SBATCH --error=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/logs/cpu_%j.err

set -euo pipefail
VALIDATION_ROOT="/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1"
PACKAGE_ROOT="${VALIDATION_ROOT}/package/KH_ARTICLE_SUBSONIC"
RECONSTRUCTION_ROOT="${PACKAGE_ROOT}/src/pinn/reconstruction/P12_PINN_TRAINER_V1"
VALIDATION_CODE="${RECONSTRUCTION_ROOT}/HPC_VALIDATION_V1"
CHECKPOINT_DIR="${VALIDATION_ROOT}/checkpoint_staging"
RUN_DIR="${VALIDATION_ROOT}/runs/cpu_v1_${SLURM_JOB_ID}"

module purge
module load pytorch-gpu/py3/2.1.1
PYTHON_BIN="$(command -v python3 || command -v python)"
test -x "${PYTHON_BIN}"
test -d "${RECONSTRUCTION_ROOT}"
test -d "${CHECKPOINT_DIR}"
test ! -e "${RUN_DIR}" || { echo "Output collision: ${RUN_DIR}" >&2; exit 2; }
mkdir -p "${RUN_DIR}"
export PYTHONNOUSERSITE=1
export PYTHONPYCACHEPREFIX="${RUN_DIR}/pycache"
export PYTHONPATH="${RECONSTRUCTION_ROOT}"
export PYTHON_BIN
export P12_PREFLIGHT_OUTPUT="${RUN_DIR}/preflight"
export P12_P1_CHECKPOINT="${CHECKPOINT_DIR}/P1_TERMINAL_CANARY.pt"
export P12_P2_PHYSICS_CHECKPOINT="${CHECKPOINT_DIR}/P2_PHYSICS_CANARY.pt"
export P12_P2_HYBRID_CHECKPOINT="${CHECKPOINT_DIR}/P2_HYBRID_CANARY.pt"

"${VALIDATION_CODE}/ENVIRONMENT_PREFLIGHT.sh" --environment-only 2>&1 | tee "${RUN_DIR}/environment.txt"
"${PYTHON_BIN}" -m unittest discover -s "${RECONSTRUCTION_ROOT}/tests" -v 2>&1 | tee "${RUN_DIR}/unit_tests.txt"
"${PYTHON_BIN}" "${VALIDATION_CODE}/VALIDATE_CHECKPOINTS.py" \
  --package-root "${PACKAGE_ROOT}" --checkpoint-dir "${CHECKPOINT_DIR}" \
  --output-dir "${RUN_DIR}/checkpoints" --device cpu 2>&1 | tee "${RUN_DIR}/checkpoint_validation.txt"
"${PYTHON_BIN}" "${VALIDATION_CODE}/COMPARE_FROZEN_INFERENCE.py" \
  --package-root "${PACKAGE_ROOT}" --checkpoint-dir "${CHECKPOINT_DIR}" \
  --strict-summary "${RUN_DIR}/checkpoints/checkpoint_validation.csv" \
  --output-dir "${RUN_DIR}/inference" --device cpu 2>&1 | tee "${RUN_DIR}/inference_comparison.txt"
