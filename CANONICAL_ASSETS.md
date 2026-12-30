# Canonical assets and current editorial status

This index identifies current active destinations and the frozen releases that
support them. Historical release trees remain immutable evidence; they are not
active navigation targets and are not recreated to satisfy old paths.

## Supersonic publication release

The current authoritative supersonic source release is the byte-preserved
migration of `09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1` from the source
workspace. Its active exported destinations are:

- Main and supplementary graphics: [`supersonic/figures/article/`](supersonic/figures/article/), with the graphics-only layout described in [`supersonic/figures/README.md`](supersonic/figures/README.md).
- Cross-regime active graphics: [`figures/`](figures/).
- Manuscript-integration copies: [`assets_article/`](assets_article/).
- Figure provenance and source mappings: [`data/figure_sources/figure_provenance_registry.csv`](data/figure_sources/figure_provenance_registry.csv), [`data/figure_sources/manuscript_asset_sync_manifest.csv`](data/figure_sources/manuscript_asset_sync_manifest.csv), and the release manifests under [`supersonic/provenance/manifests/`](supersonic/provenance/manifests/).
- Figure-generation implementations: [`scripts/figure_generation/`](scripts/figure_generation/); these are maintained generators, not a claim that every historical plot was regenerated from raw data.
- Publication reports: [`documentation/publication/`](documentation/publication/).

There are no active `supersonic/figures/repository/`, `data/`, `captions/`,
`generation_scripts/` or `historical/` subtrees. Their historical contents were
relocated to provenance or publication-release trees and remain available from
the mapping and archive locators; the old paths must not be reintroduced.

The retained historical headline counts are 5,602/6,000 direct, 5,847/6,000
PINN-seeded and 3,079/6,000 random joint successes. These are development-era
REF2000/FIX1 aggregates, not independent post-freeze coordinates. The current
publication route is nearest-anchor; the historical router assets are retained
under [`supersonic/provenance/historical_figure_tree/`](supersonic/provenance/historical_figure_tree/).

## Supersonic scientific foundations

- FIX1 spectral coordinates: [`supersonic/classical/references/`](supersonic/classical/references/).
- Selected and initialization checkpoints: [`supersonic/atlas/checkpoints/`](supersonic/atlas/checkpoints/).
- Final direct evaluation exports: [`supersonic/evaluation/results/`](supersonic/evaluation/results/).
- Shooting, modal, root and timing records: [`supersonic/benchmarks/shooting/`](supersonic/benchmarks/shooting/).
- Frozen registries and audits: [`supersonic/provenance/manifests/`](supersonic/provenance/manifests/).

The `REF2000_FIX1` symlink resolves to the copied runtime reference tree. Its
scientific target is byte-preserved; it is not an independent-test claim.

## Subsonic canonical and harmonized assets

The subsonic active scientific tree is [`subsonic/`](subsonic/), including
classical references, selected checkpoints, P1–P4 results, validation evidence
and source implementations. The completed harmonized P4 release is
[`subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/`](subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/).
Its active C1 release contains nine direct/PINN-seeded configurations (18,000
historical paired attempts) and three random seeds (6,000 historical attempts).
Earlier P4 variants remain historical evidence and are not rewritten.

- Classical TRAIN and sealed TEST data: [`subsonic/data/classical/`](subsonic/data/classical/).
- P1/P2 selected checkpoints and P3 atlas: [`subsonic/atlas/models/`](subsonic/atlas/models/).
- Frozen P0–P4 results: [`subsonic/experiments/results/`](subsonic/experiments/results/).
- Validation evidence: [`subsonic/evaluation/validation/`](subsonic/evaluation/validation/).
- Active graphics: [`subsonic/figures/article/`](subsonic/figures/article/).

There are no active `subsonic/figures/repository/` or
`subsonic/figures/historical/` destinations. Historical assets remain under
[`subsonic/provenance/historical_figure_tree/`](subsonic/provenance/historical_figure_tree/)
and the documented migration mapping.

## Independent validation and evidence index

The independent post-freeze coordinate release is indexed under
[`documentation/complementary_scientific_validation/`](documentation/complementary_scientific_validation/).
The exact populations, filters, hashes, P9 thresholds and partial P11 cost
coverage are summarized in the [claim-to-evidence register](documentation/publication/CLAIM_EVIDENCE_REGISTER.md).
Historical development aggregates and independent Sobol aggregates must not be
combined or described with one label.

## Common manuscript

[`manuscript/`](manuscript/) is an organized joint-article workspace and does not
contain an imported final manuscript snapshot. Active manuscript-integration
assets are under [`assets_article/`](assets_article/). The external manuscript
status, mapping limitations and non-compiled state are documented in
[`documentation/publication/README.md`](documentation/publication/README.md).

## Known documentary discrepancy

Some historical supersonic summaries outside `NEAREST_ANCHOR_ASSETS_V1` report
different pooled counts. They are preserved verbatim as provenance. This index
follows the user-designated final release and does not rewrite historical
documents to conceal the discrepancy.
