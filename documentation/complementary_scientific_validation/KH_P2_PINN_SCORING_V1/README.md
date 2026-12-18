# P2 independent PINN-seeded shooting scoring V1

All 6,000 individual receipts, 5,943 certified modes, the two 106-entry outer manifests, and initial seeds against the frozen direct predictions were verified. Inputs are identified by SHA-256 in STATUS.json. Scoring uses the frozen independent reference release, native reference pressure maximum mask (historical shooting convention), and pressure-derived complex alignment applied to both p and q. Primary population: 3,000 SUB + 2,997 SUP; conservative: 3,000 SUB + 2,964 SUP. The ambiguous point P2_SUP_0571 is excluded from all scoring but retained in POINTWISE.csv. No new solve or training was performed. Strict/canonical/permissive thresholds follow P2 direct scoring. The subsonic direct scorer uses the common-grid mask; the hybrid scorer uses the native mask. These are historical method-specific conventions. Paired counts compare the resulting acceptance flags at the same coordinate and model realization. They do not constitute independent Bernoulli observations. Timings are recorded root and modal execution scopes, excluding seed generation, not a new controlled T1/T2 benchmark. Error statistics are conditional on availability of the numerical result, not all attempts. Agreement with the chosen classical reference is not proof of absolute physical accuracy or global spectral uniqueness.

Reproduce using NumPy and pandas:
```
python3 -B score_p2_pinn.py --shooting KH_P2_PINN_SHOOTING_V1_REVIEW.tar.gz --reference KH_P2_REFERENCE_RELEASE_V1.tar.gz --direct-scoring KH_P2_DIRECT_SCORING_V1.tar.gz --out NEW_SCORING_DIR
```
The source archives are not included. Verify source hashes against STATUS.json before reproduction.
