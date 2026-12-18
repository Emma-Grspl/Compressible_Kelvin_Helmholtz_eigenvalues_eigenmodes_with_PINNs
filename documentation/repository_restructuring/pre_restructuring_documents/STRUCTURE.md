# Repository structure

## Root

- `README.md` introduces the physical problem, project scope, navigation, and limitations.
- `MANIFEST.json` records every migrated scientific entry, original path, destination, size, SHA-256, category, source status, and verification status. It deliberately excludes generated root metadata to avoid circular hashes.
- `CANONICAL_ASSETS.md` identifies current article-facing material without deleting historical alternatives.
- `REPRODUCIBILITY.md` and `METHODOLOGICAL_DIFFERENCES.md` document the verified reproducibility boundary and regime-specific methods.
- `manuscript/` is reserved for the future common manuscript. Regime-specific manuscript material remains under each regime's `reports/` branch.

## Regime layout

Both `subsonic/` and `supersonic/` use the following scientific roles where relevant:

- `classical/`: governing-theory material, classical solvers, anchors, spectral references, and modal references.
- `data/`: regime-specific training, validation, evaluation, and collocation data when these were supplied as standalone datasets.
- `atlas/`: selected and historical checkpoints, atlas metadata, routing identities, and model-specific source.
- `experiments/`: frozen training, inference, runtime snapshots, ablations, and result trees that belong to specific campaigns.
- `evaluation/`: validation, uncertainty, robustness, and consolidated evaluation results.
- `benchmarks/`: method-comparison and timing campaigns when explicitly identified as benchmarks.
- `figures/`: article, supplementary, repository, historical, source-data, caption, and generation-script material.
- `scripts/`: maintained or historical execution code not placed next to a more specific scientific object.
- `configs/`: configuration entry points and frozen parameter files.
- `reports/`: source-repository documentation, historical manuscripts, scientific audits, and hand-off reports.
- `provenance/`: manifests, registries, cleanup records, and scientific source maps.

Directories are not fabricated for scientific campaigns that do not exist. In particular, P1 and P2 remain subsonic identities and are not mirrored into the supersonic branch.

## Subsonic organization

The subsonic branch is structurally derived from the original repository:

- `data/classical/` retains TRAIN, sealed TEST, and modal-profile data.
- `atlas/models/` retains P1, P2, and P3 selected models, including the 50-expert P3 atlas.
- `experiments/results/p0` through `p4` retain frozen campaign snapshots and article result tables.
- `evaluation/` retains uncertainty, reproducibility, validation, and provenance checks.
- `classical/source/` and `classical/theory/` retain classical implementation and theory material.
- `figures/article/` separates main, supplementary, and table exports; `figures/repository/` preserves documentary/showcase assets; `figures/historical/` preserves revisions; `figures/generation_scripts/` retains the generators.
- `reports/manuscript_historical/` preserves the old subsonic editorial workspace.

The original top-level files, including its reconstructed `environment.yml`, are preserved under `subsonic/reports/source_repository/`.

## Supersonic organization

The numbered source layout was redistributed by scientific role:

| Original source | Unified destination |
|---|---|
| `01_CHECKPOINTS` | `supersonic/atlas/checkpoints/` |
| `02_PIPELINES` | `supersonic/scripts/pipelines/` |
| `03_REFERENCES` | `supersonic/classical/references/` |
| `04_RESULTS` | `supersonic/evaluation/results/` |
| `05_ABLATIONS` | `supersonic/experiments/ablations/` |
| `06_MANIFESTS` | `supersonic/provenance/manifests/` |
| `07_SHOOTING_BENCHMARK` | `supersonic/benchmarks/shooting/` |
| `08_RUNTIME` | `supersonic/experiments/runtime/` |
| historical `09_ARTICLE_ASSETS` | `supersonic/figures/historical/` |
| `10_MANUSCRIPT` | `supersonic/reports/manuscript_historical/` |
| `DOCUMENTATION` | `supersonic/reports/documentation/` |

The authoritative `NEAREST_ANCHOR_ASSETS_V1` release is distributed into `supersonic/figures/article/`, `repository/`, `data/`, `captions/`, and `generation_scripts/`, with release reports and manifests under the corresponding report/provenance branches.

## Figure convention

Each regime's figure tree may contain:

```text
figures/
├── article/
│   ├── main/
│   └── supplementary/
├── repository/
├── historical/
├── data/
├── captions/
└── generation_scripts/
```

Presence in `article/` means the file was supplied in an article-facing source location. It does not automatically imply approval for the future common manuscript. `CANONICAL_ASSETS.md` supplies the editorial status.

## Migration metadata

`documentation/migration/` contains the complete audit trail. `SOURCE_TO_DESTINATION_MAPPING.csv` is the authoritative relocation table; `COPY_VERIFICATION.csv` records the byte-level outcome; `PATH_COLLISIONS.csv` records collisions and their non-destructive resolution; `DUPLICATE_FILES.csv` records retained exact duplicates; and `SOURCE_BASELINE.json` records the immutable source baseline.
