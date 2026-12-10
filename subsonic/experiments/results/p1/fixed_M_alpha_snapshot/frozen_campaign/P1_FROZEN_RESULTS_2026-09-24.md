# P1 — FROZEN RESULTS — 2026-09-24

Status: **FROZEN**

## Problem

Single-point physics-only eigenpair identification.

- M = 0.5
- alpha = 0.5
- classical ci = 0.2673259130218
- Riccati representation gamma = kappa + i q
- spectral and modal branches jointly optimized from epoch 1
- no ci supervision
- no modal supervision
- no shooting loss in training
- no ci detach
- low-alpha-zero prior disabled for P1
- seeds = [1234, 2345, 3456, 4567, 5678]
- maximum training budget = 20,000 epochs

Primary fixed-budget reporting uses FINAL checkpoints.
The historical `model_best.pt` files are not primary P1 results.

## Frozen trajectory results

| seed | best epoch | best |ci-ci_ref| | best rel. err | ci rel. @5k | ci rel. @10k | ci rel. @20k | p_rel @20k |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 17000 | 2.999000e-03 | 1.1219% | 58.131% | 19.478% | 5.506% | 3.138% |
| 2345 | 17000 | 8.030000e-05 | 0.0300% | 0.615% | 2.411% | 3.687% | 1.603% |
| 3456 | 17400 | 4.628000e-03 | 1.7312% | 59.964% | 3.550% | 2.211% | 3.988% |
| 4567 | 6400 | 5.286000e-05 | 0.0198% | 3.660% | 3.293% | 4.463% | 3.309% |
| 5678 | 5100 | 4.223000e-04 | 0.1580% | 5.099% | 2.201% | 3.723% | 1.679% |

## Main result

All five seeds reach the neighborhood of the classical target eigenvalue
during training.

Therefore, at M=0.5 and alpha=0.5, the physics-only objective contains
sufficient information to reach the target eigenpair without classical
spectral or modal supervision.

However, the target eigenvalue is not stably retained by the optimization.
Several trajectories pass extremely close to ci_ref and subsequently move
away from it while the physics loss and modal reconstruction can continue
to improve.

The P1 result is therefore an optimization/selection and stabilization
problem, not evidence that the governing equations lack enough information
to identify the eigenpair.

Modal audits additionally show that the network reconstructs the associated
mode rather than merely predicting an accidentally correct scalar ci.
Pressure reconstruction becomes accurate even when the terminal spectral
prediction has drifted from the classical root.

This motivates P2: sparse spectral and Riccati-modal anchors will be used
to stabilize the target eigenpair while keeping the architecture, physics
loss, sampling and optimizer identical between physics-only and hybrid
experiments.

## Existing associated analyses

- analysis/p1_eigenpair_audit_10k_all_seeds.csv
- analysis/p1_primitive_error_decomposition_10k.csv
- analysis/P1_FROZEN_2026-09-24_trajectory.csv

Any future P1 experiment must use a new directory and must not overwrite
these frozen runs.
