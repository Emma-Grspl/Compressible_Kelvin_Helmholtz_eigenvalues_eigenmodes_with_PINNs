# P2 classical shooting scoring and five-method consolidation — V1

All 317 outer manifest entries, 313 batches, 10,000 individual receipts and 7,829 reconstructed mode files were checked. The plan manifest and the dispatch hash match the preflight; all planned attempts match exactly by ID and numeric values, with dispatch order interleaved by regime and method. The external shooting archive digest matches the supplied SHA-256 file. References were not used during shooting; scoring does not invoke a solver or training.

The native-reference-pressure mask is used for all methods in the consolidated tables. Changing the direct prediction mask convention does not change any canonical acceptance flag. Direct rows use a synthetic availability flag in the consolidation script solely to evaluate shared acceptance expressions; direct predictions are not certified classical roots. Failure taxonomy separates unavailable roots, uncertified reconstructions, spectral mismatches and remaining modal mismatches.

Primary scoring population: 27,989 of 28,000 logical evaluations; 11 rows at P2_SUP_0571 excluded. Conservative population: 27,868; the additional 121 rows correspond to 11 continuation-only coordinates repeated across configurations/methods. The same coordinates recur across model realizations and seeds, and are not independent samples. Subsonic direct ALL includes N680, N720 and N800; N720_ONLY is the appropriate matched anchor-budget subset. Nearest and IDW each have one deterministic seed per coordinate; random and hybrid have three realizations. No claim of statistically significant superiority follows from differences in aggregate rates.

- POINTWISE.csv, SUMMARY.csv, ERROR_STATISTICS.csv, FAILURES.csv, TIMINGS.csv: classic shooting only.
- SUMMARY_ALL_METHODS.csv: primary and conservative populations, three acceptance scenarios, configurations and aggregate rates.
- FAILURE_TAXONOMY.csv: canonical failure counts, both populations.
- PAIRED_CLASSIC_HYBRID.csv: coordinate-paired acceptance counts for every classical seed method versus each hybrid configuration.
- ERROR_STATISTICS_ALL.csv: conditional error distributions; missing results are not silently assigned zero error.
- STATUS.json and CONSOLIDATION_STATUS.json: source hashes, counts and scope.

The recorded classical shooting timings exclude seed construction and are descriptive measurements, not controlled T1/T2 repeats. Numerical agreement is relative to the selected reference, not absolute physical error or global branch uniqueness.

Reproduce (NumPy and pandas required), with original input archives and previously extracted direct/hybrid scoring folders:

```
python3 -B score_p2_classic.py --shooting KH_P2_CLASSIC_SHOOTING_V1_REVIEW.tar.gz --plan KH_P2_CLASSIC_SHOOTING_V1.tar.gz --reference KH_P2_REFERENCE_RELEASE_V1.tar.gz --direct-scoring KH_P2_DIRECT_SCORING_V1.tar.gz --out NEW_CLASSIC_SCORING
python3 -B consolidate.py --classic NEW_CLASSIC_SCORING --direct KH_P2_DIRECT_SCORING_V1 --hybrid KH_P2_PINN_SCORING_V1 --out NEW_CLASSIC_SCORING
```

Source archives are not included. Verify source hashes against the status files. No changes were made to any reference or checkpoint. P4 threshold sensitivity and P5 failure classification for P2 are consolidated; the existing historical analyses remain separate.
