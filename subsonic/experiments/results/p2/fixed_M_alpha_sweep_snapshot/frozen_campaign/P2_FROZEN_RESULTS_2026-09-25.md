# P2 — FROZEN RESULTS

**Freeze date:** 2026-09-25

## Scope

P2 studies the fixed-Mach parametric problem at

- M = 0.5,
- alpha in [0.1, 0.8],
- five paired deterministic seeds:
  1234, 2345, 3456, 4567, 5678.

The retained comparison is:

1. physics-only:
   w_ci_supervision = 0,
   w_riccati_gamma_supervision = 0;

2. hybrid:
   w_ci_supervision = 5,
   w_riccati_gamma_supervision = 1.

Both variants use the same architecture, optimizer, sampling,
physics terms, training budget and seed for each paired experiment.

The retained hybrid anchor positions are

    alpha = [0.1, 0.287, 0.52, 0.8].

Spectral and modal networks are optimized jointly from the first epoch.
No Stage-0 / Stage-1 decomposition, spectral freezing, shooting loss,
low-alpha eigenvalue prior or ci smoothness regularizer is active in
the final P2 protocol.

All final comparisons use the fixed-budget terminal checkpoint

    checkpoint_epoch_20000.pt

rather than model_best.pt.

## Final audit

The consolidated audit evaluates:

- 121 alpha values for dense spectral accuracy;
- the four exact supervision coordinates separately;
- 11 stratified alpha values for classical Riccati matching;
- 11 stratified alpha values for pressure-mode diagnostics;
- 11 stratified alpha values for direct gamma = kappa + i q comparison;
- a deterministic 21 x 129 alpha-xi grid for the common physics residual.

## Aggregate results

| Metric | Physics-only | Hybrid | Change |
|---|---:|---:|---:|
| Mean ci MAE | 2.23727449e-02 | 3.14488084e-03 | -85.94% |
| Mean p relative L2 | 5.724% | 1.194% | -79.13% |
| Mean gamma core relative L2 | 10.653% | 2.497% | -76.57% |
| Mean median classical matching | 2.83158051e-03 | 1.61356105e-03 | -43.02% |
| Mean anchor ci MAE | 3.06588737e-02 | 8.82146874e-04 | -97.12% |
| Mean deterministic physics objective | 3.46487714e-04 | 6.70800655e-04 | not used as eigenpair-selection metric |

## Paired-seed consistency

Hybrid supervision improves dense ci MAE for 5/5 paired seeds.

Hybrid supervision improves mean pressure-mode error for 5/5
paired seeds.

Hybrid supervision improves mean core gamma error for 5/5
paired seeds.

The median classical matching residual improves for 4/5
paired seeds. The remaining seed stays at the same O(1e-3) matching scale.

Thus the spectral and modal gains are not produced by one favorable
initialization; they are reproduced across all five paired seeds.

## Important physics-loss observation

The deterministic common-physics objective is deliberately reported
separately from eigenpair correctness.

The clearest example is seed 2345:

- physics-only:
  ci MAE = 2.16083934e-02,
  p relative L2 = 7.513%,
  gamma core relative L2 = 14.086%,
  physics objective = 1.85845900e-04;

- hybrid:
  ci MAE = 1.97266894e-03,
  p relative L2 = 1.635%,
  gamma core relative L2 = 3.347%,
  physics objective = 2.20237812e-03.

The hybrid eigenpair is substantially more accurate even though its
deterministic physics objective is larger.

This directly supports the distinction between minimizing the retained
physics constraints and identifying the correct eigenpair.

## Scientific conclusion

P2 supports two complementary conclusions.

**1. Physics-only training does not reliably identify the correct
parametric eigenpair.**

The physics-only networks can achieve small deterministic physics
residuals while retaining appreciable spectral and modal errors.

**2. Sparse joint spectral and modal supervision stabilizes eigenpair
recovery.**

Four spectral + Riccati modal anchors reduce the mean dense spectral
error, pressure-mode error and primary Riccati-field error across all
five paired seeds while leaving the underlying physical model,
architecture and optimization protocol unchanged.

The key result is therefore not that supervision merely lowers the
training loss. Rather, it resolves the eigenpair-selection ambiguity
left by the physics-only objective.

## Frozen artifacts

Primary numerical products:

- analysis/P2_FINAL_classical_ci_reference.csv
- analysis/P2_FINAL_spectral_points.csv
- analysis/P2_FINAL_anchor_points.csv
- analysis/P2_FINAL_matching_points.csv
- analysis/P2_FINAL_modal_points.csv
- analysis/P2_FINAL_gamma_points.csv
- analysis/P2_FINAL_physics_audit.csv
- analysis/P2_FINAL_run_summary.csv
- analysis/P2_FINAL_paired_summary.csv
- analysis/P2_FINAL_variant_summary.csv
- analysis/P2_FINAL_AUDIT_METADATA.json

Training artifacts:

- ten terminal checkpoint_epoch_20000.pt files;
- corresponding config.csv and history.csv files;
- training logs and launch configuration.

No P2 training or audit artifact should be modified after this freeze.
