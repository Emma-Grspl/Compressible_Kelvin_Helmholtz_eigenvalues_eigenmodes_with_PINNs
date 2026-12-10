# Supersonic nearest-anchor final statistics

## Scope and provenance

All values below are post-processed from the frozen canonical nearest-anchor release and shooting benchmark. No training, shooting, classical solve, anchor creation, or scientific-result mutation was performed by this asset build. The exhaustive machine-readable companion is `09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1/DATA/SUPERSONIC_NEAREST_ANCHOR_FINAL_STATISTICS.csv`.

## Direct atlas outcomes

| Atlas | S5 | S8 | Joint |
|---|---:|---:|---:|
| REFERENCE | 1880 / 2000 | 1991 / 2000 | 1879 / 2000 |
| SEED_2345 | 1841 / 2000 | 1991 / 2000 | 1837 / 2000 |
| SEED_3456 | 1890 / 2000 | 1991 / 2000 | 1886 / 2000 |
| Pooled descriptive | 5611 / 6000 | 5973 / 6000 | 5602 / 6000 |

## PINN-seeded shooting outcomes

| Atlas | S5 | S8 confirmed | Joint confirmed | Uncertified |
|---|---:|---:|---:|---:|
| REFERENCE | 1957 | 1949 | 1949 | 8 |
| SEED_2345 | 1955 | 1947 | 1947 | 8 |
| SEED_3456 | 1959 | 1951 | 1951 | 8 |
| Pooled | 5871 | 5847 | 5847 | 24 |

## Paired direct-to-hybrid transitions

| Atlas | Both succeed | Direct only | Hybrid only | Neither | Net hybrid gain |
|---|---:|---:|---:|---:|---:|
| REFERENCE | 1860 | 19 | 89 | 32 | +70 |
| SEED_2345 | 1820 | 17 | 127 | 36 | +110 |
| SEED_3456 | 1868 | 18 | 83 | 31 | +65 |
| Pooled | 5548 | 54 | 299 | 99 | +245 |

The paired calculation is the appropriate comparison: the hybrid method adds 299 successes among direct failures while losing 54 direct successes, for a net pooled gain of 245.

## Random shooting and timing

Single-start random shooting yields 3,079 pooled joint successes (1,077, 1,010, and 992 for seeds 11939, 24471, and 39077). Mean all-attempt times are 0.0110026063415 s for direct PINN, 1.69179461819968 s for PINN-seeded shooting, and 19.5573143772778 s for random shooting. The direct protocol is warm and excludes checkpoint loading and reference scoring; shooting timings include failed attempts.


## Router coverage and local performance

| Expert | Routed targets |
|---|---:|
| PINN_01 | 33 |
| PINN_02 | 58 |
| PINN_03 | 37 |
| PINN_04 | 27 |
| PINN_05 | 28 |
| PINN_06 | 223 |
| PINN_07 | 172 |
| PINN_08 | 91 |
| PINN_09 | 167 |
| PINN_10 | 127 |
| PINN_11 | 107 |
| PINN_12 | 123 |
| PINN_13 | 195 |
| PINN_14 | 201 |
| PINN_15 | 155 |
| PINN_16 | 121 |
| PINN_17 | 135 |

The route is shared by the three atlas realizations. Local joint outcomes are:

| Expert | N | REF joint | 2345 joint | 3456 joint |
|---|---:|---:|---:|---:|
| PINN_01 | 33 | 23 | 25 | 25 |
| PINN_02 | 58 | 19 | 14 | 27 |
| PINN_03 | 37 | 18 | 19 | 18 |
| PINN_04 | 27 | 16 | 13 | 16 |
| PINN_05 | 28 | 24 | 23 | 22 |
| PINN_06 | 223 | 215 | 222 | 221 |
| PINN_07 | 172 | 166 | 167 | 167 |
| PINN_08 | 91 | 91 | 91 | 91 |
| PINN_09 | 167 | 167 | 167 | 160 |
| PINN_10 | 127 | 127 | 126 | 127 |
| PINN_11 | 107 | 107 | 107 | 107 |
| PINN_12 | 123 | 123 | 111 | 123 |
| PINN_13 | 195 | 195 | 176 | 178 |
| PINN_14 | 201 | 193 | 200 | 193 |
| PINN_15 | 155 | 151 | 155 | 155 |
| PINN_16 | 121 | 121 | 91 | 121 |
| PINN_17 | 135 | 123 | 130 | 135 |

## Direct spectral and modal metric distributions

The conditional rows use only joint successes. Relative errors and overlaps are dimensionless; absolute phase-speed errors use the normalized phase-speed convention, and `omega_i_abs_error` is the temporal-growth-rate error.

| Atlas | Subset | Metric | N | Mean | Median | P95 | Min | Max |
|---|---|---|---:|---:|---:|---:|---:|---:|
| REFERENCE | all | cr_abs_error | 2000 | 0.00240294 | 0.00147697 | 0.00772169 | 1.40112e-06 | 0.0399925 |
| REFERENCE | all | ci_abs_error | 2000 | 0.00151209 | 0.000773858 | 0.00481891 | 8.2432e-08 | 0.0552086 |
| REFERENCE | all | cr_relative_error | 2000 | 0.015659 | 0.00426393 | 0.0501446 | 2.87694e-06 | 0.799851 |
| REFERENCE | all | ci_relative_error | 2000 | 0.0252531 | 0.0143706 | 0.0835931 | 1.64864e-06 | 1.10417 |
| REFERENCE | all | omega_i_abs_error | 2000 | 0.000270744 | 0.000110626 | 0.0011086 | 1.70925e-08 | 0.00951185 |
| REFERENCE | all | p_rel_l2 | 2000 | 0.0139349 | 0.0110883 | 0.0336135 | 0.0032954 | 0.104814 |
| REFERENCE | all | p_overlap | 2000 | 0.999851 | 0.999939 | 0.999987 | 0.994492 | 0.999995 |
| REFERENCE | all | dp_overlap | 2000 | 0.99534 | 0.999582 | 0.999939 | 0.158997 | 0.999963 |
| REFERENCE | joint pass | cr_abs_error | 1879 | 0.00187081 | 0.00135878 | 0.00554347 | 1.40112e-06 | 0.00991598 |
| REFERENCE | joint pass | ci_abs_error | 1879 | 0.00115163 | 0.000715462 | 0.0038846 | 8.2432e-08 | 0.00996435 |
| REFERENCE | joint pass | cr_relative_error | 1879 | 0.00720291 | 0.0039665 | 0.0244742 | 2.87694e-06 | 0.0975978 |
| REFERENCE | joint pass | ci_relative_error | 1879 | 0.0204185 | 0.0130613 | 0.0669915 | 1.64864e-06 | 0.0988608 |
| REFERENCE | joint pass | omega_i_abs_error | 1879 | 0.000227297 | 9.71245e-05 | 0.000962098 | 1.70925e-08 | 0.0016535 |
| REFERENCE | joint pass | p_rel_l2 | 1879 | 0.0134001 | 0.0108956 | 0.0293852 | 0.0032954 | 0.0750993 |
| REFERENCE | joint pass | p_overlap | 1879 | 0.999867 | 0.999941 | 0.999987 | 0.997176 | 0.999995 |
| REFERENCE | joint pass | dp_overlap | 1879 | 0.998554 | 0.999623 | 0.999939 | 0.861253 | 0.999963 |
| SEED_2345 | all | cr_abs_error | 2000 | 0.00260053 | 0.00140994 | 0.00953088 | 9.60325e-07 | 0.040223 |
| SEED_2345 | all | ci_abs_error | 2000 | 0.00163546 | 0.000986463 | 0.00454819 | 1.11601e-07 | 0.0446727 |
| SEED_2345 | all | cr_relative_error | 2000 | 0.0170398 | 0.00415139 | 0.0506264 | 3.13879e-06 | 0.804459 |
| SEED_2345 | all | ci_relative_error | 2000 | 0.0278194 | 0.0177563 | 0.0810326 | 2.23201e-06 | 0.768672 |
| SEED_2345 | all | omega_i_abs_error | 2000 | 0.000279842 | 0.000135363 | 0.00107695 | 1.68473e-08 | 0.00846481 |
| SEED_2345 | all | p_rel_l2 | 2000 | 0.0137758 | 0.0115151 | 0.0298268 | 0.00298845 | 0.0665577 |
| SEED_2345 | all | p_overlap | 2000 | 0.999868 | 0.999934 | 0.999987 | 0.997783 | 0.999996 |
| SEED_2345 | all | dp_overlap | 2000 | 0.997018 | 0.999648 | 0.999901 | 0.556471 | 0.999962 |
| SEED_2345 | joint pass | cr_abs_error | 1837 | 0.00179751 | 0.00126614 | 0.00563633 | 9.60325e-07 | 0.00983017 |
| SEED_2345 | joint pass | ci_abs_error | 1837 | 0.00124023 | 0.000860777 | 0.00370883 | 1.11601e-07 | 0.00984841 |
| SEED_2345 | joint pass | cr_relative_error | 1837 | 0.00664187 | 0.00376308 | 0.0214404 | 3.13879e-06 | 0.0990283 |
| SEED_2345 | joint pass | ci_relative_error | 1837 | 0.0222155 | 0.0158579 | 0.0653227 | 2.23201e-06 | 0.0998307 |
| SEED_2345 | joint pass | omega_i_abs_error | 1837 | 0.000238786 | 0.000115752 | 0.000959418 | 1.68473e-08 | 0.00145288 |
| SEED_2345 | joint pass | p_rel_l2 | 1837 | 0.0133609 | 0.0113639 | 0.0280672 | 0.00298845 | 0.0637358 |
| SEED_2345 | joint pass | p_overlap | 1837 | 0.999878 | 0.999935 | 0.999988 | 0.997967 | 0.999996 |
| SEED_2345 | joint pass | dp_overlap | 1837 | 0.998809 | 0.999679 | 0.999903 | 0.863943 | 0.999962 |
| SEED_3456 | all | cr_abs_error | 2000 | 0.00249548 | 0.00152765 | 0.0073079 | 1.6852e-06 | 0.0355339 |
| SEED_3456 | all | ci_abs_error | 2000 | 0.00163515 | 0.00091868 | 0.00489652 | 4.23091e-09 | 0.0452522 |
| SEED_3456 | all | cr_relative_error | 2000 | 0.0154493 | 0.00467815 | 0.0462678 | 4.65682e-06 | 0.710677 |
| SEED_3456 | all | ci_relative_error | 2000 | 0.0276177 | 0.0169266 | 0.0832371 | 8.46182e-08 | 0.83705 |
| SEED_3456 | all | omega_i_abs_error | 2000 | 0.000286653 | 0.000128253 | 0.00112797 | 8.12217e-10 | 0.00857463 |
| SEED_3456 | all | p_rel_l2 | 2000 | 0.0127025 | 0.010426 | 0.030325 | 0.00345726 | 0.0710335 |
| SEED_3456 | all | p_overlap | 2000 | 0.999885 | 0.999946 | 0.999986 | 0.997474 | 0.999994 |
| SEED_3456 | all | dp_overlap | 2000 | 0.996221 | 0.999627 | 0.99992 | 0.260791 | 0.999962 |
| SEED_3456 | joint pass | cr_abs_error | 1886 | 0.00203049 | 0.00145609 | 0.00590783 | 1.6852e-06 | 0.00978317 |
| SEED_3456 | joint pass | ci_abs_error | 1886 | 0.00126177 | 0.000836041 | 0.00388579 | 4.23091e-09 | 0.00935896 |
| SEED_3456 | joint pass | cr_relative_error | 1886 | 0.00777726 | 0.00421246 | 0.0237754 | 4.65682e-06 | 0.0966215 |
| SEED_3456 | joint pass | ci_relative_error | 1886 | 0.0226664 | 0.0153676 | 0.0688609 | 8.46182e-08 | 0.0998552 |
| SEED_3456 | joint pass | omega_i_abs_error | 1886 | 0.000243911 | 0.000114191 | 0.00097085 | 8.12217e-10 | 0.00174368 |
| SEED_3456 | joint pass | p_rel_l2 | 1886 | 0.0124902 | 0.0103359 | 0.0288234 | 0.00345726 | 0.0689197 |
| SEED_3456 | joint pass | p_overlap | 1886 | 0.999891 | 0.999947 | 0.999986 | 0.997622 | 0.999994 |
| SEED_3456 | joint pass | dp_overlap | 1886 | 0.998562 | 0.999659 | 0.999921 | 0.896937 | 0.999962 |

## Three-realization robustness and failure motifs

Pointwise joint-success patterns ordered REFERENCE/SEED_2345/SEED_3456 are: `000` = 69, `001` = 16, `010` = 3, `011` = 33, `100` = 6, `101` = 72, `110` = 36, `111` = 1765. Pattern `000` is persistent joint failure and `111` persistent joint success. Intermediate patterns are fixed-realization disagreements, not population probabilities or a controlled seed-only experiment. S5 component failure groups and all expert-level S5/S8/joint totals are provided in the companion CSV.

## Shooting gates and numerical-versus-physical outcomes

| Configuration | Roots | S5 | Certified | Uncertified | S8 | Joint | No root |
|---|---:|---:|---:|---:|---:|---:|---:|
| PINN_SEEDED_REFERENCE | 1957 | 1957 | 1949 | 8 | 1949 | 1949 | 43 |
| PINN_SEEDED_SEED_2345 | 1955 | 1955 | 1947 | 8 | 1947 | 1947 | 45 |
| PINN_SEEDED_SEED_3456 | 1959 | 1959 | 1951 | 8 | 1951 | 1951 | 41 |
| RANDOM_11939 | 1082 | 1080 | 1078 | 4 | 1077 | 1077 | 918 |
| RANDOM_24471 | 1013 | 1011 | 1010 | 3 | 1010 | 1010 | 987 |
| RANDOM_39077 | 1000 | 996 | 993 | 7 | 992 | 992 | 1000 |

`NO_CONVERGED_ROOT` is a numerical failure. `RECONSTRUCTION_NOT_CERTIFIED` means that a converged S5 root did not yield a certified modal reconstruction and is neither silently converted into S8 failure nor counted as success. `EVALUATED` modes are then scored against S8. Consequently, root convergence, S5, certification, S8, and joint success must not be conflated.

## Timing and objective calls by campaign

| Configuration | Mean total (s) | Median | P95 | Mean calls | Median calls | P95 calls |
|---|---:|---:|---:|---:|---:|---:|
| PINN_SEEDED_REFERENCE | 1.72431 | 1.23113 | 1.8983 | 26.3715 | 21 | 31 |
| PINN_SEEDED_SEED_2345 | 1.69342 | 1.19354 | 1.90518 | 26.4725 | 21 | 32 |
| PINN_SEEDED_SEED_3456 | 1.65765 | 1.22963 | 1.93318 | 26.006 | 21 | 36 |
| RANDOM_11939 | 18.7212 | 8.08495 | 62.4649 | 228.611 | 153 | 705.05 |
| RANDOM_24471 | 20.06 | 18.536 | 64.6509 | 233.547 | 225 | 695.1 |
| RANDOM_39077 | 19.8907 | 17.9909 | 61.7355 | 238.601 | 220 | 722.1 |

Pooled all-attempt timing is:

| Method | N | Joint | Mean (s) | Median | P95 | Cumulative | Cost/joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct PINN | 6000 | 5602 | 0.0110026063415 | 0.01110386 | 0.011636751 | 66.0156380489997 | 0.0117842981165655 |
| PINN-seeded shooting | 6000 | 5847 | 1.69179461819968 | 1.21671051602532 | 1.91151892361144 | 10150.7677091981 | 1.73606425674672 |
| Random shooting | 6000 | 3079 | 19.5573143772778 | 17.1818091522437 | 62.7360122180078 | 117343.886263667 | 38.1110380849843 |

The random/PINN-seeded speedup is 11.5600996521018 by mean attempt time and 21.9525503948812 by cumulative CPU seconds per joint success. Direct spectral and modal mean times, pooled objective-call distributions, joint-success timing distributions, and configuration-level conditional spectral/modal metrics are recorded in the companion CSV. These are stored evaluation-time sums, not Slurm campaign wall times.

## Random multi-start reuse

| Ordering | Budget | Joint | Joint (%) | Mean attempts | Mean s | Median s | P95 s | CPU s/joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 11939_24471_39077 | 1 | 1077 | 53.85 | 1 | 18.7212 | 8.08495 | 62.4649 | 34.7656 |
| 11939_24471_39077 | 2 | 1515 | 75.75 | 1.461 | 28.4299 | 9.84325 | 95.0869 | 37.5312 |
| 11939_24471_39077 | 3 | 1715 | 85.75 | 1.703 | 33.6935 | 9.84325 | 123.628 | 39.2927 |
| 11939_39077_24471 | 1 | 1077 | 53.85 | 1 | 18.7212 | 8.08495 | 62.4649 | 34.7656 |
| 11939_39077_24471 | 2 | 1501 | 75.05 | 1.461 | 28.3321 | 9.84325 | 94.4828 | 37.7509 |
| 11939_39077_24471 | 3 | 1715 | 85.75 | 1.71 | 33.7686 | 10.9445 | 124.013 | 39.3803 |
| 24471_11939_39077 | 1 | 1010 | 50.5 | 1 | 20.06 | 18.536 | 64.6509 | 39.7228 |
| 24471_11939_39077 | 2 | 1515 | 75.75 | 1.495 | 29.5182 | 21.5484 | 96.2755 | 38.9679 |
| 24471_11939_39077 | 3 | 1715 | 85.75 | 1.737 | 34.7818 | 21.5484 | 124.275 | 40.5618 |
| 24471_39077_11939 | 1 | 1010 | 50.5 | 1 | 20.06 | 18.536 | 64.6509 | 39.7228 |
| 24471_39077_11939 | 2 | 1459 | 72.95 | 1.495 | 30.1614 | 22.4373 | 96.4069 | 41.3453 |
| 24471_39077_11939 | 3 | 1715 | 85.75 | 1.7655 | 35.5559 | 22.4373 | 124.013 | 41.4646 |
| 39077_11939_24471 | 1 | 992 | 49.6 | 1 | 19.8907 | 17.9909 | 61.7355 | 40.1022 |
| 39077_11939_24471 | 2 | 1500 | 75 | 1.5035 | 29.6852 | 22.2637 | 95.3394 | 39.5803 |
| 39077_11939_24471 | 3 | 1714 | 85.7 | 1.7525 | 35.1217 | 22.3434 | 124.013 | 40.9822 |
| 39077_24471_11939 | 1 | 992 | 49.6 | 1 | 19.8907 | 17.9909 | 61.7355 | 40.1022 |
| 39077_24471_11939 | 2 | 1458 | 72.9 | 1.5035 | 30.4287 | 22.5759 | 96.5259 | 41.7403 |
| 39077_24471_11939 | 3 | 1714 | 85.7 | 1.774 | 35.8231 | 22.5759 | 124.013 | 41.8006 |

These rows retrospectively combine the three unchanged single-start random campaigns. They are not new shooting calculations and the orderings are not independent experiments.

## Exact provenance

- Direct predictions and metrics: `09_ARTICLE_ASSETS/NEAREST_ANCHOR_RELEASE_V1`; manifest SHA-256 `d0d3591f5f88f9e324d0a63f6af76143a1d1102592f8270635efd60875a1bc7d`.
- Shooting roots, modal certification, and timing: `07_SHOOTING_BENCHMARK/NEAREST_ANCHOR_V1`; modal table SHA-256 `e92b80bc2ff3454d76703426ecbcf14151299fa1829e4416790b0b52b3aea59d`.
- Classical catalogue: `03_REFERENCES/REF2000_CLASSICAL_2000.csv`; SHA-256 `c582927eadcf6c66dac6bcfb4c6476aa18683a656a9ec1578a7ace3f0f65fdcf`.
- Random multi-start summary: `07_SHOOTING_BENCHMARK/COMPARATIVE_RESULTS/FINAL_ANALYSIS_V1/RANDOM_MULTISTART_SUMMARY.csv`; SHA-256 `7c73752fd33fb76cce30f3edae2f2bb23fe4a7c54053ae1aa41ff0ed39bc949a`.
- Every numerical CSV row contains its source path and source SHA-256.

## Interpretation limits

- Pooled atlas rows are descriptive; the three atlases are not IID replicates.
- REFERENCE was selected during development.
- FIX1 is a sampled classical support, not a certified global instability domain or stability boundary.
- Numerical root convergence, S5, modal certification, S8, and joint success remain distinct gates.
- The unchanged random multi-start analysis is retrospective reuse of three stored campaigns.
