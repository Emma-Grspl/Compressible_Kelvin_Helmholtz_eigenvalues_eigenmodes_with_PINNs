# Pending subsonic harmonization

## Available now

The migration preserves the complete local subsonic state available on 2026-12-10, including:

- classical TRAIN and sealed TEST data;
- selected P1 and P2 checkpoints;
- the P3 50-expert atlas and its routing metadata;
- P0–P4 historical results and evaluations;
- historical direct, PINN-seeded, random-shooting, and random-multistart outputs;
- validation, uncertainty, provenance, figures, tables, scripts, and configurations.

These files are inventoried and hash-verified. They remain valid historical records of their own protocols.

## Not yet available locally

Complementary harmonization campaigns are running externally on Jean Zay. Expected future imports include, where actually produced and certified:

- harmonized classical-solver outputs;
- logarithmic random initializations;
- harmonized PINN-seeded shooting;
- matched spectral and modal certification;
- evaluation on a common grid and mask;
- matched computational comparisons.

No result from these campaigns is inferred or synthesized in this repository.

## Publication consequence

Historical P4 outputs are not designated as the final common-article comparison. Current subsonic article-facing figures and tables are preserved, but promotion into the common `manuscript/` tree waits for the harmonized campaign import and editorial review.

## Future import protocol

When the external campaigns finish:

1. inventory every delivered file with size and SHA-256;
2. record source system, campaign identifier, configuration, and transfer provenance;
3. place new results in a distinct harmonized-release directory without overwriting historical P4 data;
4. document any canonical-selection decision explicitly;
5. update `MANIFEST.json`, `CANONICAL_ASSETS.md`, and the final migration/provenance reports in a new commit;
6. verify Git LFS objects and the remote commit after push.

The current repository structure reserves `subsonic/experiments/`, `evaluation/`, `benchmarks/`, `figures/`, and `provenance/` for this later addition without creating placeholder scientific results.
