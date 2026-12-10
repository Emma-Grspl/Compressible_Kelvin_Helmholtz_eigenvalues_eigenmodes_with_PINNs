# Shooting benchmark design clarification

## Purpose and preservation rule

07_SHOOTING_BENCHMARK/MANIFESTS/BENCHMARK_DESIGN.json is a historical manifest and is intentionally left unchanged. Its random_distribution and solver_parameters fields contain PENDING_HISTORICAL_SOURCE_RECOVERY. This does not mean the executed protocol is unknowable: the pinned historical runner and physical solver transferred into the repository contain the executed values. This clarification records that source-backed recovery without rewriting history.

## Frozen source hashes

- BENCHMARK_DESIGN.json: 832988548ea54c672bce27e4d84728717b3a24da7578c4e6ff7f0c5b7fc6adcb.
- PIPELINE/s4ab_final_4methods_v1_1.py: 54d544d65bc61c64423290e7b6f780db34734a596abbc2c6c0bb2eb3bd3397ef.
- PIPELINE/p1_riccati_physical_v1.py: 655695d1fe44b2fd6094292cc587371674a7fc9029751d94943135d93fcad8cf.

The manifest remains authoritative for the six configuration identities, 2,000 targets per configuration, checkpoint/route/reference inputs, CPU timing declaration, and scoring-only use of references. The runners are authoritative for the placeholder numerical details below.

## Recovered initializations

The three random single-start configurations use campaign seeds 11939, 24471, and 39077. For each method family, campaign seed, and target ID, a deterministic NumPy seed is the little-endian integer represented by the first eight bytes of SHA-256 over:

S4AB_4METHODS_V1|<family>|<campaign_seed>|<target_id>

For RANDOM_SHOOTING:

- seed_cr is uniform on [0.02, 0.60];
- log(seed_ci) is uniform between log(1e-4) and log(0.15), hence seed_ci is log-uniform on [1e-4, 0.15];
- no reference value is used to initialize or select a root.

The final six-configuration benchmark uses unperturbed PINN predictions for the three PINN-seeded configurations, as recorded by the final manifest. The older source runner also documents jittered historical method families; these must not be attributed to the final six configurations when pinn_initialization_perturbed is false.

## Recovered root configuration

The common ROOTCFG in the pinned runner is:

| Parameter | Value |
|---|---:|
| integrator | DOP853 |
| root_tolerance | 1e-8 |
| ci_floor | 1e-12 |
| ci_upper | 0.20 |
| cr_half_width | 0.20 |
| ci_factor | 100 |
| direct_ci_switch | 1e-3 |
| direct_ci_scale_floor | 1e-4 |
| log_ci_diff_step | 1e-4 |
| linear_ci_diff_step | 1e-3 |
| optimizer_xtol | 1e-11 |
| optimizer_ftol | 1e-11 |
| optimizer_gtol | 1e-11 |
| max_nfev | 100 |

The physical solver defines five fallback settings, tried in order:

| Name | extent | matching_y | max_step | rtol | atol |
|---|---:|---:|---:|---:|---:|
| nominal | 20 | 1.0 | 0.50 | 1e-9 | 1e-11 |
| strict_L30 | 30 | 1.0 | 0.25 | 1e-10 | 1e-12 |
| strict_L40 | 40 | 1.0 | 0.20 | 1e-11 | 1e-13 |
| strict_L30_y0p5 | 30 | 0.5 | 0.20 | 1e-11 | 1e-13 |
| strict_L30_y1p5 | 30 | 1.5 | 0.20 | 1e-11 | 1e-13 |

Only initial guesses differ across compared root solvers; the pinned runner states that the Riccati numerical settings are common.

## Reporting rule

Methods/F06/S13 must cite both the historical design manifest and this clarification with the pinned runner hashes. They must say “source-recovered executed settings,” not imply that the placeholder fields were populated contemporaneously. Any discrepancy between a derived output and these frozen sources is a stop condition and must not be resolved by editing the historical manifest.

