# Professional repository audit — 2026-12-30

## Executive status

This audit hardens the local repository provenance and verification surface without
rerunning any scientific workflow. The result is **PARTIAL**: the baseline and
read-only/static checks are recorded, the four-file LFS canary is materialized and
hash-verified, but the metadata pytest tier is blocked because `pytest` is not
installed in the available local Python environments. No dependency was installed
and no remote CI run is claimed.

The work is on the local branch `codex/professional-audit-20261230`. The technical
commit is `c635417c94c6fcbfc353d8881aae756098c939f2`, based on baseline
`c34965deccc33acbf8955e86719a18456f10d971`. No push, tag, release, licence change,
training, shooting, classical solve, Slurm job, timing rerun, full evaluation or
full LFS fetch was performed.

## Instructions and scope

The attached task documents were treated as the requested audit specification;
they were not treated as scientific data. The implementation is limited to
read-only aggregation of frozen releases, active documentation corrections,
static validation, synthetic verification primitives and a draft metadata CI
workflow. Historical scientific files and the French source documents were left
byte-identical.

## Baseline and protected snapshot

The reproducibility receipt is in
[`REPOSITORY_BASELINE_20261230`](../reproducibility/REPOSITORY_BASELINE_20261230/).
It records 62,360 tracked paths, 59,819 protected scientific paths, 11,647 LFS
pointer paths, 11,647 materialized LFS files, and zero missing tracked paths. The
inventory does not imply a full rehash of the approximately 49 GB checkout:
large materialized LFS files are protected by their declared content OID, while
small files carry computed SHA-256 values.

The protected comparison receipt
[`PROTECTED_COMPARISON.txt`](../reproducibility/REPOSITORY_BASELINE_20261230/PROTECTED_COMPARISON.txt)
compares the baseline with the audit commit for `subsonic/`, `supersonic/`,
`archives/`, `documentation/complementary_scientific_validation/` and
`data/figure_sources/`. It reports zero changed tracked paths and zero untracked
paths in those scopes. No checkpoint, reference mode, result table, historical
figure, manifest, archive or raw receipt was modified. The unrelated untracked
user file `phasediagram (2).jpg` remains untracked and was not touched.

## Documentation and evidence changes

The active README and reproducibility instructions now distinguish historical
development-era aggregates from post-freeze independent populations. In
particular, the historical P2 aggregates remain 18,000 subsonic and 6,000
supersonic evaluations; they are not relabelled as independent coordinates.
Independent primary P2 scoring is recorded as 1,000 subsonic and 999 scorable
supersonic coordinates, with `P2_SUP_0571` explicitly retained as ambiguous and
not silently substituted. The canonical-budget subsonic result (2,979/3,000) is
kept distinct from the all-nine configuration aggregate (8,939/9,000).

Stale active paths and the obsolete “harmonization remains in progress” wording
were reconciled without rewriting historical reports. The timing release link now
resolves to `documentation/historical_publication_releases/article_assets/releases/KH_COMPUTATIONAL_TIMING_V1/`.
The active asset index points to existing figure/provenance locations rather than
invented legacy paths.

The claim/evidence register is available as
[`CLAIM_EVIDENCE_REGISTER.csv`](CLAIM_EVIDENCE_REGISTER.csv),
[`CLAIM_EVIDENCE_REGISTER.json`](CLAIM_EVIDENCE_REGISTER.json), and its
[`human guide`](CLAIM_EVIDENCE_REGISTER.md). It contains 19 rows, with source,
scoring and output hashes checked against the frozen files. It does not claim a
fresh replay: `REPLAYED` is not asserted. It records that global branch identity
is not proven and that P11 construction-cost coverage is partial (87 of 246
supersonic modal profiles matched to complete generation/job records).

## Verification matrix

| Check | Status | Evidence or boundary |
|---|---|---|
| Python syntax compilation | **OK** | `py_compile` passed for repository/verification/test modules and vector export helper. |
| Git whitespace check | **OK** | `git diff --check` passed. |
| Active documentation links/anchors | **OK** | `ACTIVE_DOC_LINK_CHECK PASS errors=[]`. |
| Active wrapper absolute paths | **OK** | Five active wrappers checked. |
| Four-file LFS canary inputs | **OK** | `verify_tiers.py --mode canary --check-inputs`; all four materialized files have SHA-256 equal to their declared OID. |
| Claim/evidence hashes | **OK** | `CLAIM_REGISTER_CHECK:PASS rows=19`. |
| Baseline inventory uniqueness | **OK** | `BASELINE_UNIQUENESS:PASS rows=62360`. |
| Metadata pytest tier | **BLOCKED** | `pytest` is absent from the current Python 3.14 environment and the checked Python 3.11 environment; no install was attempted. |
| Fresh clone, full LFS, archive/checkpoint/figure tiers | **NOT_RUN** | Explicitly outside this bounded audit. |
| Historical execution, training, shooting, solver, Slurm, timing | **NOT_RUN** | No scientific execution performed. |
| Public CI | **ABSENT / NOT_RUN** | `.github/workflows/metadata.yml` is a draft only; it was not pushed or observed remotely. |

### Canary receipt

The allowlist is [`CANARY_LFS_ALLOWLIST.csv`](../../scripts/verify/CANARY_LFS_ALLOWLIST.csv).
It contains four files totaling exactly 14,302,838 declared bytes (13.640249 MiB):

1. subsonic checkpoint `model_state.pt` — OID
   `1559159e16fc755887ac28c061e0d3c365bceeca273040108792d3b843265d94`;
2. subsonic sealed label `T2000_0000.npz` — OID
   `53755ad48870dc3e8ca6e03e14ddc3974990d624a60296cb56aa710c7a88ef25`;
3. supersonic reference checkpoint `PINN_09/selected_checkpoint.pt` — OID
   `6ffb47513d4e84c3169d36ebbe921b4aca9f4f9a4997b6e54717c7420881d940`;
4. supersonic reference mode `target_0667/mode_strict.npz` — OID
   `d330e4acb93430198c0679e7f333c0cbce883ee19421f3f341e747945433240f`.

This is an input-integrity check, not a model inference or scientific replay.

## Scientific and reproducibility limits

The frozen releases support the documented population counts and row-level
claims, but they do not justify stronger statements. In particular:

- no global supersonic branch identity is certified;
- P2 historical aggregates are not independent post-freeze samples;
- P2_SUP_0571 is unresolved rather than replaced;
- P9 strict, canonical and permissive rows are preserved as released, not
  re-scored here;
- P11 does not provide complete construction-cost coverage or a full break-even
  analysis;
- no new PINN inference, classical reference solve, shooting campaign or timing
  measurement was made;
- a fresh clone and full LFS availability remain unverified in this turn;
- the external LaTeX manuscript was not imported and no LaTeX compilation is
  claimed.

## Files delivered

- [`AUDIT_STATUS.json`](AUDIT_STATUS.json) — machine-readable status, counts,
  exact commands and blockers.
- [`PROFESSIONAL_REPOSITORY_AUDIT_20261230.md`](PROFESSIONAL_REPOSITORY_AUDIT_20261230.md) — this report.
- [`CLAIM_EVIDENCE_REGISTER.csv`](CLAIM_EVIDENCE_REGISTER.csv) and JSON/guide.
- [`REPOSITORY_BASELINE_20261230`](../reproducibility/REPOSITORY_BASELINE_20261230/) — baseline inventory, coverage and comparison receipt.
- [`scripts/verify/verify_tiers.py`](../../scripts/verify/verify_tiers.py) — tier-aware verifier.
- [`scripts/verify/validation_primitives.py`](../../scripts/verify/validation_primitives.py) — synthetic-safe validation primitives.
- [`.github/workflows/metadata.yml`](../../.github/workflows/metadata.yml) — draft metadata workflow, not remotely active.

## Decisions left to the maintainer

No licence, citation/DOI metadata, publication tag, release, public visibility
change or GitHub push was made. Those are deliberate maintainer decisions. The
next safe step is author review of this report and, if approved, creation of an
isolated metadata environment with the pinned requirements followed by the
metadata tier. Any broader canary, archive or execution tier should remain an
explicitly authorized action.

## Reproduction commands used

```text
python3 scripts/verify/verify_tiers.py --mode canary --dry-run
python3 scripts/verify/verify_tiers.py --mode canary --check-inputs
python3 -m py_compile ...
git diff --check
```

The metadata command was attempted as
`python3 scripts/verify/verify_tiers.py --mode metadata` and stopped with
`No module named pytest`; the environment was not modified.
