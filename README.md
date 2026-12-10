# Compressible Kelvin–Helmholtz eigenvalues and eigenmodes with PINNs

This repository is the unified scientific record for a study of compressible Kelvin–Helmholtz shear-layer instability in subsonic and supersonic regimes. It preserves classical spectral references, complex eigenmodes, physics-informed neural-network (PINN) atlases, direct neural predictions, shooting-based comparisons, frozen article assets, and their provenance.

The repository unifies organization, not physics. Subsonic and supersonic models, datasets, classical references, routing rules, and results remain separate scientific contracts. Files migrated from the two source workspaces are byte-identical unless a documented portability adaptation explicitly states otherwise.

## Scientific scope

The project studies complex phase speeds and eigenmodes of a compressible shear layer. Classical solvers provide reference eigenpairs. PINNs enforce governing equations and boundary or matching conditions while learning spectral quantities and, where available, complex modal fields. Frozen evaluations compare direct PINN inference with PINN-seeded shooting and random shooting under regime-specific protocols.

The subsonic branch retains the P0–P4 progression, including fixed-point and parametric PINNs, the deterministic 50-expert C50/N720 atlas, classical TRAIN and sealed TEST references, ablations, and historical method comparisons. The supersonic branch retains 17 local experts in the `REFERENCE`, `SEED_2345`, and `SEED_3456` atlas realizations, 51 selected checkpoints, REF2000 FIX1 references and modes, autonomous nearest-anchor routing, shooting campaigns, ablations, timings, and publication assets.

## Current publication record

`supersonic/figures/` contains the current supersonic publication release migrated from `NEAREST_ANCHOR_ASSETS_V1`. The release includes F01–F08, S01/S01B/S01C, main and supplementary tables, captions, source data, generators, and validation reports. Its retained headline joint-success counts are 5,602/6,000 for direct PINN, 5,847/6,000 for PINN-seeded shooting, and 3,079/6,000 for random shooting. Older router results and other historical assets remain available but are not substituted for this release.

Subsonic harmonization campaigns are still running externally. The repository preserves the complete local subsonic state available at migration time, but historical P4 outputs are not declared to be the final common-article comparison. See [PENDING_SUBSONIC_HARMONIZATION.md](documentation/publication/PENDING_SUBSONIC_HARMONIZATION.md).

## Navigation

- `subsonic/`: classical data and code, datasets, PINN atlas, P1–P4 experiments, evaluations, figures, scripts, reports, and provenance.
- `supersonic/`: REF2000 FIX1 references, checkpoint atlases, pipelines, evaluations, shooting benchmarks, ablations, figures, reports, and provenance.
- `manuscript/`: workspace reserved for the future common manuscript, supplementary material, and bibliography.
- `documentation/`: migration, reproducibility, methodology, and publication status.
- [STRUCTURE.md](STRUCTURE.md): directory conventions and detailed map.
- [CANONICAL_ASSETS.md](CANONICAL_ASSETS.md): current article-facing assets and their status.
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md): what can and cannot currently be reproduced.
- [METHODOLOGICAL_DIFFERENCES.md](METHODOLOGICAL_DIFFERENCES.md): factual separation of the two regimes.
- [MANIFEST.json](MANIFEST.json): source-to-destination scientific manifest with SHA-256 verification status.

## Reproducibility status

The migration provides documentary and artifact-level integrity: every copied source file was checked against its inventoried SHA-256. It does not claim that every historical script is directly executable from its new path. Original files retain macOS and Jean Zay paths for provenance, and only the verified internal supersonic reference symlink was rewritten. The portability map and unresolved dependency register are under `documentation/migration/`.

No training, inference, shooting, classical reconstruction, figure generation, or numerical benchmark was executed during the repository fusion. Numerical reproducibility was not retested.

The reconstructed subsonic environment specification is retained at `subsonic/reports/source_repository/environment.yml`. There is no single certified environment for both regimes. Historical validators and run scripts are preserved, but their new-location execution must first be reviewed against `PORTABLE_PATH_MAP.json` and the regime-specific audit reports.

## Large scientific files

Git LFS is required. After cloning, run:

```bash
git lfs install
git lfs pull
git lfs fsck
```

LFS stores checkpoints, NumPy archives, compressed scientific datasets, and binary publication assets. A successful Git checkout without a successful LFS transfer is not a complete scientific backup.

## Migration provenance

The complete source inventories, mapping, duplicate register, collision resolution, dependency audit, copy verification, and final migration report are stored in `documentation/migration/`. The source workspaces were treated as read-only inputs.

No DOI, publication status, authorship list, affiliation, ORCID record, or license is inferred here. Those items must be supplied by the authors before formal public release or reuse terms can be stated.
