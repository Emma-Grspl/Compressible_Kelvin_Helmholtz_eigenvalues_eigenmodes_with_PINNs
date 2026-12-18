# F04 frozen inference/export specification

## Status

Direct neural modal fields are not stored in the repository. The final direct evaluator writes scalar spectral predictions, S8 metrics, timings, hashes, and status only. The per-task MODES_S8_GRID.npz files under the shooting benchmark contain classical shooting reconstructions and are not direct PINN predictions.

This document specifies a future minimal inference-only export. It does not authorize or perform it.

## Frozen cases

| Role | target_id | parent/candidate | Mach | alpha | checkpoint SHA-256 | reference mode SHA-256 | frozen rule |
|---|---:|---|---:|---:|---|---|---|
| typical | 667 | PINN_09 / D_PINN_09 | 1.325 | 0.244446279 | 6ffb47513d4e84c3169d36ebbe921b4aca9f4f9a4997b6e54717c7420881d940 | 356f9632231a17d60c9b10f338014d31e96490f26a1565222b4d97894f2807ca | nearest median p_rel_l2 among REFERENCE joint successes excluding PINN_02 |
| difficult | 48 | PINN_01 / P01_WIDTH_X1P5 | 1.025 | 0.05 | 2b49eebeb87b17a85acd76d1bb929fa20457c884f9dd51164ef25d99761de88e | daae73e4192018d13e40a4093df8b5ab257967cddcf1f03172bf77b98543b39a | minimum dp_overlap among REFERENCE modal failures with S5 pass |
| direct representation | 6 | PINN_02 / P02_DIRECT_P_SCALED | 1.0 | 0.062299268 | 05553d45142741513e4729c474f7c0bb1433a606fcb9a7039baffa760253b3f0 | 296ab4e114e2e2b71fc490b7aeb0bf4d17a5bbc7fcec563c9f917afb07e058cd | nearest median p_rel_l2 among PINN_02 joint successes |

The current scalar metrics are frozen in 04_RESULTS/REFERENCE/POINTWISE_FIX1_2000.csv. The selection must not be changed after viewing exported curves without a dated protocol amendment.

## Exact evaluation geometry and reference fields

For every case:

1. Verify checkpoint and mode hashes before loading.
2. Load reference arrays y, kappa, q, p_real, p_imag.
3. Use grid y_grid = linspace(-12, 12, 241), exactly matching the frozen S8 scorer.
4. Interpolate complex reference pressure and kappa/q onto that grid.
5. Define pprime_ref = p_ref * (kappa_ref + i q_ref).
6. Define mask = abs(p_ref) >= 0.02 * max(abs(p_full_reference)); require at least 32 points.
7. Use the exact historical y-to-xi mapping and frozen candidate loader used by evaluate_v3.py.

## Representation-specific neural export

For PINN_09 and PINN_01, the model output is kappa_pred, q_pred, log_amp_pred. Integrate q by the frozen trapezoidal rule with zero phase at the center, form p_pred_unaligned = exp(clipped log_amp + i phase), then pprime_pred_unaligned = p_pred_unaligned * (kappa_pred + i q_pred).

For PINN_02, the p_scaled direct model returns four physical channels: Re(p_pred_unaligned), Im(p_pred_unaligned), Re(pprime_pred_unaligned), Im(pprime_pred_unaligned). Do not manufacture kappa, q, or log-amplitude fields for this model.

Compute the frozen complex alignment factor

a = vdot(p_pred_unaligned[mask], p_ref[mask]) / vdot(p_pred_unaligned[mask], p_pred_unaligned[mask]).

Export both unaligned and aligned fields, using p_pred = a p_pred_unaligned and pprime_pred = a pprime_pred_unaligned for visual comparison. The same factor must be applied to pressure and derivative. Recompute p_rel_l2, p_overlap, dp_overlap, mask_n, and modal_pass and require agreement with the stored row within documented numerical tolerance before accepting the export.

## Required output bundle

One NPZ and one JSON sidecar per target:

- identifiers: target_id, parent, candidate, Mach, alpha;
- hashes: checkpoint, reference mode, loader, scorer, mapping source;
- grid/reference: y, xi, mask, p_ref, pprime_ref, kappa_ref, q_ref;
- common predictions: p_pred_unaligned, pprime_pred_unaligned, alignment_factor, p_pred, pprime_pred;
- Riccati candidates only: kappa_pred, q_pred, log_amp_pred, phase_pred;
- PINN_02 only: raw_direct_channels and modal_variant=p_scaled;
- metrics: stored and recomputed p_rel_l2, p_overlap, dp_overlap, mask_n, modal_pass;
- runtime metadata: dtype, device, software versions, UTC timestamp, inference-only flag.

Complex arrays may be stored as NumPy complex arrays and must also be exportable as real/imag columns in plot-ready CSV.

## Safety contract

The exporter must run with gradients disabled, load the selected frozen checkpoints read-only, evaluate only the three frozen coordinates, and write only below 09_ARTICLE_ASSETS/generated/F04/. It must not import or call any training loop, optimizer, shooting solver, benchmark driver, or classical recomputation. Existing files are never overwritten.

