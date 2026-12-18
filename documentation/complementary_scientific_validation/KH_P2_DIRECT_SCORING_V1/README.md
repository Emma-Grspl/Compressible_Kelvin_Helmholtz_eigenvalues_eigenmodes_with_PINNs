# P2 blind direct scoring — V1

Frozen inputs: see STATUS.json for exact SHA-256 hashes. The 12,000 predictions are scored against the independently generated classical reference release V1. Primary population: 9,000 SUB + 2,997 SUP. Conservative population: 9,000 SUB + 2,964 SUP. P2_SUP_0571 is unscored in all configurations. The 11 extended-continuation references are included only in the primary population.

The historical mask convention is preserved (SUB direct: common-grid reference pressure maximum; SUP: native maximum). Pressure-derived complex alignment is applied to both pressure and physical derivative. The native-mask sensitivity is also stored; no joint decisions change. Derivative relative error is diagnostic, not an additional acceptance criterion. Spectral witnesses check historical spectral predictions, not bitwise reproduction of historical modes.

Files:
- P2_DIRECT_POINTWISE_12000.csv: complete prediction and score table, including unscored rows.
- SUMMARY.csv: counts, rates, and descriptive historical comparisons by population/configuration.
- ERROR_STATISTICS.csv: error and overlap distributions.
- THRESHOLD_SENSITIVITY.csv: strict, canonical, permissive scenarios.
- FAILURE_COUNTS.csv and P2_DIRECT_FAILURES.csv: failure categories and pointwise failures.
- EXTENDED_CONTINUATION_DIAGNOSTICS.csv: sensitivity population details.
- AMBIGUOUS_UNSCORED.csv: three predictions at the unresolved coordinate, with no assigned reference.
- CANARY_AUDIT_501.csv: historical spectral witness checks.
- score_p2_direct.py: reproducible scorer, tested on the actual archives.

Reproduction (NumPy, pandas required):
```
python3 -B score_p2_direct.py --direct P2_DIRECT_V1_20261215_145404_REVIEW.tar.gz --reference KH_P2_REFERENCE_RELEASE_V1.tar.gz --historical KH_COMPLEMENTARY_LOCAL_V1_20261215_095200_REVIEW.tar.gz --out NEW_SCORING_DIRECTORY
```
The source archives are not included. No model was retrained, no inference rerun and no classical solve performed. Historical comparisons are descriptive: reference generators and sampling distributions are not identical, and configurations share physical coordinates. Do not count repetitions as independent observations. This release covers direct predictions only; shooting scoring remains pending.
