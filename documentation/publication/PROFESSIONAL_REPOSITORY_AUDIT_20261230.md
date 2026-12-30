# Professional repository audit — final claim-register correction — 2026-12-30

## Executive status

The accepted lightweight reproducibility verification remains valid at the
tested commit 4506603a4ce2b3c7c968f4e9ede2b496134d5d0a. This bounded follow-up
is documentation-only: it corrects population metadata, extends the frozen
claim-to-evidence index, and validates its CSV/JSON/hash integrity. It does
not rerun the metadata tier, CPU canaries, timing, inference, shooting,
classical solvers, training, Slurm, full LFS fetch, remote CI or publication
release actions.

The repository status remains PARTIAL. The changes are being committed locally
after the tested commit; no push, tag, release, licence change or manuscript
import was performed.

## Newly executed documentary checks

### Register generation

Command:

    python3 scripts/verify/build_claim_evidence_register.py

Exit code: 0. The generator derived populations from frozen pointwise/reference
records and asserted the following counts before writing the outputs:

| frozen population | unique coordinates |
| --- | ---: |
| historical subsonic direct | 2,000 |
| historical supersonic direct | 2,000 |
| independent subsonic PINN-seeded | 1,000 |
| independent subsonic random | 1,000 |
| independent supersonic PINN-seeded | 999 |
| independent supersonic random | 999 |
| independent nearest-anchor and IDW, subsonic | 1,000 |
| independent nearest-anchor and IDW, supersonic | 999 |

The historical counts were checked against the frozen historical pointwise
tables, while the independent counts were checked against the frozen P2
pointwise tables and primary masks. Attempt counts, denominators, thresholds,
masks and scientific result values were not changed.

### CSV/JSON and hash validation

Command:

    python3 scripts/verify/validate_claim_evidence_register.py

Exit code: 0. The regenerated outputs contain 39 unique claim IDs, 64 populated
path/hash associations and 21 distinct referenced files. CSV and JSON rows and
field order match exactly. Every populated source, scoring-script and output
path exists and its SHA-256 equals the register value.

The previous pre-extension coverage is recorded explicitly: 19 unique claims,
36 path/hash associations and 12 distinct referenced files. These are not
interchangeable counts; the report now defines all three quantities.

### Protected-scope and formatting checks

Commands:

    BASE=c34965deccc33acbf8955e86719a18456f10d971
    git diff --name-only $BASE HEAD -- subsonic/ supersonic/ archives/ documentation/complementary_scientific_validation/ data/figure_sources/
    git diff --check

Both completed successfully. The protected scientific scopes have zero changed
paths relative to the baseline, and the diff has no whitespace errors. The
untracked user file phasediagram (2).jpg remains untouched and unstaged.

## Corrected and extended evidence

The register now includes explicit rows for:

- canonical frozen SUB and SUP reference-atlas populations;
- historical PINN-seeded and random shooting outcomes;
- independent subsonic nearest-anchor and IDW comparisons, in addition to the
  existing SUP rows;
- T0 historical spectral-search timing summaries;
- T1 direct-inference timing summaries in both regimes;
- T2 subsonic fixed-root timing and historical supersonic modal reconstruction;
- frozen supersonic seed-robustness and targeted-ablation summaries.

P9 descriptions now identify a paired physics-informed PINN versus data-only
comparison, with paired-profile units, common routed coordinates, the
241-point grid, the native-reference-pressure mask and complex pressure
alignment. It is not described as an independent or causal comparison.

P11 is described as exact mode-SHA attribution coverage: 87 of 246 profiles.
The remaining 159 are unattributed; allocation hours are not utilization, and
the entry does not claim full construction cost, break-even or speedup.

The REFERENCE_BRANCH_IDENTITY entry is labelled subsonic+supersonic. The
release contains 2,000 combined rows, 1,999 primary coordinates and 1,988
conservative coordinates. Those values are not presented as a
supersonic-only population, and global branch identity remains explicitly
unproven.

## Historical evidence versus newly executed checks

The numerical result, timing, robustness, ablation and cost values in the
register are historical frozen evidence. They were read and hashed; no scorer,
solver, model, timing driver or training code was executed for them in this
turn.

The newly executed checks in this turn are limited to:

- the register generator and its frozen population assertions;
- exact CSV/JSON row comparison;
- source/scoring/output SHA-256 validation;
- duplicate-ID validation;
- protected-scope and whitespace checks.

The previously accepted lightweight checks (metadata tier and the two frozen
CPU canaries) remain historical evidence at tested commit
4506603a4ce2b3c7c968f4e9ede2b496134d5d0a and were not rerun unnecessarily.

## Failed, blocked and unresolved items

No authorized documentary check failed. The following limitations remain:

- No historical-specific nearest-anchor or IDW pointwise release was
  established. The register records this as
  HISTORICAL_NEAREST_IDW_SOURCE_GAP rather than relabelling independent
  CLASSIC rows as historical.
- The external LaTeX manuscript was not imported; the register is therefore a
  scientific evidence index, not a complete manuscript-level audit.
- Global branch identity is not proven and P2_SUP_0571 remains unresolved.
- P9 remains a paired protocol-specific ablation, not a causal or
  statistically independent comparison.
- P11 remains partial cost attribution, not full construction accounting.
- The archived timing values preserve their original populations, hardware
  qualifications, repeat policies and non-end-to-end perimeters.
- Full LFS/archive/checkpoint/figure/result tiers, historical execution,
  remote GitHub Actions and publication-release checks remain unexecuted.

## Exact changes made

- updated scripts/verify/build_claim_evidence_register.py to derive and assert
  coordinate populations from frozen records, correct the historical and
  independent counts, clarify P9/P11 metadata, and add traceable frozen
  evidence groups;
- added scripts/verify/validate_claim_evidence_register.py for local
  CSV/JSON/ID/hash validation;
- regenerated documentation/publication/CLAIM_EVIDENCE_REGISTER.csv and
  CLAIM_EVIDENCE_REGISTER.json;
- updated CLAIM_EVIDENCE_REGISTER.md with the evidence-index classification,
  coverage-count distinction and population/selection caveats;
- updated AUDIT_STATUS.json with the tested commit, documentation-only scope,
  current counts, validation commands and remaining limitations;
- updated this report.

No protected scientific artifact, result table, checkpoint, reference mode,
figure, historical report, scoring definition, mask, threshold, licence or
untracked user file was modified.

## Remaining author decisions and readiness

Author decisions are still required for licence, citation/DOI, manuscript
locators, release/tag/push policy and whether broader reproducibility tiers
should be authorized.

The repository is ready for author review of the corrected scientific evidence
index and the bounded local reproducibility surface. It is not ready for an
unconditional global reproducibility or publication-release PASS. The machine
status remains PARTIAL by design.
