# Repository structure

This document describes the implemented repository, not a proposed layout.

```text
ARTICLE_KH/
├── README.md
├── REPOSITORY_STRUCTURE.md
├── documentation/
│   ├── methodology/ publication/ reproducibility/
│   ├── complementary_scientific_validation/
│   ├── computational_benchmark/ cross_regime_audit/
│   ├── historical_publication_releases/ migration/
│   └── repository_restructuring/
├── data/figure_sources/
├── scripts/{figure_generation,repository}/
├── figures/{main,supplementary,article}/
├── assets_article/{main,supplementary}/
├── subsonic/
│   ├── atlas/ classical/ configs/ data/ evaluation/ experiments/
│   ├── figures/{main,supplementary,article}/
│   └── provenance/ reports/ scripts/
├── supersonic/
│   ├── atlas/ benchmarks/ classical/ evaluation/ experiments/
│   ├── figures/{main,supplementary,article}/
│   └── provenance/ reports/ scripts/
└── test/
```

## Separation of concerns

Executable code resides in `scripts/` and regime-specific source trees.
Numerical data and machine-readable results stay in data, evaluation, experiment,
and preserved-release trees. Checkpoints live under the atlas trees; their
authoritative identities are the regime model registries. Documentation and
audit evidence live under `documentation/` or regime `reports/`. Active figure
directories contain only README files and PDF, PNG, or SVG graphics.

The three `article/` figure directories are finalized title-free variants. The
root `assets_article/` hierarchy is the manuscript-integration view generated
from those common active sources. It contains no numerical inputs or scripts.

## Canonical scientific artifacts

- Subsonic models: `subsonic/atlas/models/` and `MODEL_REGISTRY.csv`.
- Supersonic models: `supersonic/atlas/checkpoints/`, with identities and hashes
  in `supersonic/provenance/manifests/`.
- Subsonic classical references: `subsonic/data/classical/` plus preserved
  experiment and provenance evidence.
- Supersonic classical references: `supersonic/classical/references/` and the
  canonical publication-release manifest.
- Independent validation: `documentation/complementary_scientific_validation/`.
- Timing evidence: `documentation/computational_benchmark/`.
- Cross-regime reconciliation: `documentation/cross_regime_audit/`.

## Historical material and traceability

Opaque historical names remain inside preserved releases when required for
manifests, loading, or scientific traceability. The previous mixed figure trees
were relocated byte-identically to regime `provenance/historical_figure_tree/`
and `documentation/historical_publication_releases/`. Their contents remain
scientific evidence, not active navigation. The complete mapping, including
SHA-256 before and after each relocation, is
`documentation/repository_restructuring/old_to_new_path_mapping.csv`.

`data/figure_sources/figure_provenance_registry.csv` links every active output to
its preserved release asset, SHA-256, destination, style contract, and
materialization status. Numerical source paths and original plotting scripts
remain documented in the adjacent release manifests.

The `test/` suite has a small CPU-only smoke mode and an exhaustive local mode.
Regime-specific frozen validators retain strict checkpoint loading and scientific
canaries instead of duplicating architectures or tolerances in a new wrapper.
