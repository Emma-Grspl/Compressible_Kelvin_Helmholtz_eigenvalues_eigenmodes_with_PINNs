# Canonical assets and current editorial status

## Supersonic publication release

The current authoritative supersonic asset release is the byte-preserved migration of:

`KH_ARTICLE_SUPERSONIC/09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1`

Its principal destinations are:

- Main figures F01–F08: `supersonic/figures/article/main/`
- Supplementary figures S01, S01B, and S01C: `supersonic/figures/article/supplementary/`
- Main tables T01–T03: `supersonic/figures/article/main/tables/`
- Supplementary tables S01 and S02A–S02D: `supersonic/figures/article/supplementary/tables/`
- Repository-title figure versions and previews: `supersonic/figures/repository/`
- Figure source data: `supersonic/figures/data/`
- Captions and per-asset metadata: `supersonic/figures/captions/` and the asset directories
- Generation scripts: `supersonic/figures/generation_scripts/`
- Release reports: `supersonic/reports/publication_release/`
- Release-level manifests: `supersonic/provenance/canonical_publication_release/`

The retained release-level headline counts are 5,602/6,000 joint successes for direct PINN, 5,847/6,000 for PINN-seeded shooting, and 3,079/6,000 for random shooting. Nearest-anchor routing is the current publication routing. Historical router assets remain under `supersonic/figures/historical/` and are not substituted.

## Supersonic scientific foundations

- REF2000 FIX1 spectral coordinates: `supersonic/classical/references/REF2000_CLASSICAL_2000.csv`
- Full FIX1 modal tree: `supersonic/classical/references/REF2000_FIX1`
- Selected and initialization checkpoints: `supersonic/atlas/checkpoints/`
- Final direct evaluation exports: `supersonic/evaluation/results/`
- Shooting, modal, root, and timing records: `supersonic/benchmarks/shooting/`
- Frozen registries and scientific audits: `supersonic/provenance/manifests/`

The internal `REF2000_FIX1` link was rewritten only to point to the copied target inside this repository. Its resolved scientific directory is byte-preserved.

## Subsonic canonical and harmonized assets

The local subsonic repository contains article-facing figures and tables under
`subsonic/figures/article/`, plus classical references, selected checkpoints,
P1–P4 results, validation evidence, and generation sources. Those artifacts are
preserved in full. The migration-era note that harmonization was still pending
has been superseded: the frozen harmonized P4 release is now present at
`subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/`. Its active
C1 comparison covers nine direct/PINN-seeded configurations (18,000 paired
attempts) and three random seeds (6,000 attempts). Earlier P4 variants remain
historical evidence and are not rewritten.

Key preserved collections include:

- Classical TRAIN and sealed TEST modal references: `subsonic/data/classical/`
- P1/P2 selected checkpoints and P3 50-expert atlas: `subsonic/atlas/models/`
- Frozen P0–P4 results: `subsonic/experiments/results/`
- Scientific and integrity validations: `subsonic/evaluation/validation/`
- Available main and supplementary figure exports: `subsonic/figures/article/`
- Asset catalogues and historical revisions: `subsonic/figures/repository/` and `subsonic/figures/historical/`

## Common manuscript

`manuscript/` contains the organized joint-article workspace. The active
manuscript-integration assets are under `assets_article/`. Regime-specific
provenance copies remain separate and must not be overwritten by editorial
updates.

## Known documentary discrepancy

Some historical supersonic summaries outside `NEAREST_ANCHOR_ASSETS_V1` report different pooled counts. They are preserved verbatim as provenance. This index follows the user-designated final release and does not rewrite those historical documents to conceal the discrepancy.
