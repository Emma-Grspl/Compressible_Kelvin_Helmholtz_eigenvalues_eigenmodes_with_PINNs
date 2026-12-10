#!/bin/bash

set -euo pipefail

cd "$WORK/These_PINN_KH_RT" || exit 1

export PYTHONPATH="$PWD:$PWD/classic_supersonic/src:${PYTHONPATH:-}"

EVAL="scripts/pinn_supersonic/reviewer_runs/evaluate_reviewer_v64.py"

run_eval() {
    local tag="$1"
    local run_root="$2"
    local stage="$3"
    local checkpoint="$4"

    echo
    echo "===================================================================================================="
    echo "$tag | $stage"
    echo "===================================================================================================="

    python "$EVAL" \
      --tag "$tag" \
      --run-root "$run_root" \
      --stage "$stage" \
      --checkpoint "$checkpoint" \
      --device cpu
}


# ==============================================================================
# N76 SEED 1 = production model
# ==============================================================================

N76_S1="assets/pinn_supersonic/atlas2d_v1_continuousM_fullc_v1/N76/runs"

run_eval \
  N76_fullc_seed1 \
  "$N76_S1" \
  spectral_prefit \
  best_spectral_prefit_checkpoint.pt

run_eval \
  N76_fullc_seed1 \
  "$N76_S1" \
  modal_stage \
  best_modal_frozen_spectrum_checkpoint.pt

run_eval \
  N76_fullc_seed1 \
  "$N76_S1" \
  joint \
  best_joint_checkpoint.pt


# ==============================================================================
# N76 SEED 2
# ==============================================================================

N76_S2="assets/pinn_supersonic/reviewer_runs/N76_fullc_seed2/runs"

run_eval \
  N76_fullc_seed2 \
  "$N76_S2" \
  spectral_prefit \
  best_spectral_prefit_checkpoint.pt

run_eval \
  N76_fullc_seed2 \
  "$N76_S2" \
  modal_stage \
  best_modal_frozen_spectrum_checkpoint.pt

run_eval \
  N76_fullc_seed2 \
  "$N76_S2" \
  joint \
  best_joint_checkpoint.pt


# ==============================================================================
# N76 SEED 3
# ==============================================================================

N76_S3="assets/pinn_supersonic/reviewer_runs/N76_fullc_seed3/runs"

run_eval \
  N76_fullc_seed3 \
  "$N76_S3" \
  spectral_prefit \
  best_spectral_prefit_checkpoint.pt

run_eval \
  N76_fullc_seed3 \
  "$N76_S3" \
  modal_stage \
  best_modal_frozen_spectrum_checkpoint.pt

run_eval \
  N76_fullc_seed3 \
  "$N76_S3" \
  joint \
  best_joint_checkpoint.pt


# ==============================================================================
# N60 — THREE SEEDS
# ==============================================================================

for seed in 1 2 3; do

    tag="N60_fullc_seed${seed}"

    run_eval \
      "$tag" \
      "assets/pinn_supersonic/reviewer_runs/${tag}/runs" \
      joint \
      best_joint_checkpoint.pt

done


# ==============================================================================
# N76 ANCHORS ONLY
# ==============================================================================

run_eval \
  N76_anchors_only \
  assets/pinn_supersonic/reviewer_runs/N76_anchors_only/runs \
  joint \
  best_joint_checkpoint.pt


echo
echo "===================================================================================================="
echo "ALL REVIEWER V64 DIRECT EVALUATIONS COMPLETED"
echo "===================================================================================================="
