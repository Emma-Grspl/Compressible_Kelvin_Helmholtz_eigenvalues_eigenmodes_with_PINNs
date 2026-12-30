# Methodological differences between the subsonic and supersonic branches

The unified repository preserves two related but non-interchangeable scientific workflows. The points below are limited to distinctions documented by the migrated sources.

## Study progression and atlas structure

The subsonic repository is organized as P0–P4. It includes fixed-point physics-only PINNs (P1), parametric physics-only and hybrid models (P2), a deterministic atlas of 50 local experts (P3), and historical method comparisons (P4). Its canonical source description identifies 720 classical TRAIN profiles and 2,000 sealed TEST profiles for the subsonic workflow.

The supersonic repository uses 17 local experts in three atlas realizations: a development-selected `REFERENCE` realization and two fixed-protocol retrainings, `SEED_2345` and `SEED_3456`. It preserves 51 selected checkpoints and available initialization checkpoints. These three realizations are not documented as IID replicates.

## Classical supervision and evaluation references

Subsonic data retain distinct classical and P3-specific sealed-reference contracts, as documented by the source repository. P1/P2/P3 identities and datasets remain separate.

Supersonic supervision uses complete spectral-modal anchor allocations, while final evaluation uses the 2,000-coordinate REF2000 FIX1 reference and associated modes. The source audit states that REF2000 participated in development and atlas selection; it must not be described as a never-seen independent test set.

The two regimes' classical references are never merged or substituted. Similar file counts do not imply identical sampling domains, branch definitions, or evaluation contracts.

## Modal representations and routing

The supersonic archive contains two modal representations and model-specific pipelines; their selected representation is retained per expert. The current publication routing is autonomous nearest-anchor routing.

The subsonic P3 atlas uses its frozen deterministic atlas metadata and local chart transformations. No nearest-anchor supersonic router is imposed on the subsonic atlas, and no subsonic P1/P2 analogue is fabricated for the supersonic branch.

## Direct prediction and shooting comparisons

Both regimes contain direct PINN, PINN-seeded shooting, and random-shooting evidence, but the campaign definitions, random initializations, evaluation masks, certifications, and timing scopes are regime-specific. Historical timing values must not be combined into a single cost comparison without verifying matched hardware and end-to-end boundaries.

The current supersonic publication release uses nearest-anchor results. The subsonic P4 comparison is preserved as historical evidence, and the completed harmonized P4 release is present at `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/`. Its status is documented in `CANONICAL_ASSETS.md`; the migration-era pending note remains historical.

## Reproducibility boundary

The subsonic source supplies a reconstructed macOS-compatible environment and previous limited local checkpoint/canary evidence. The supersonic source preserves a larger transferred runtime and exact path mappings, but explicitly classifies general script portability as partial. Neither statement was revalidated numerically during fusion.

## Claims to avoid

- Do not describe the unified repository as a scientifically merged training dataset.
- Do not treat subsonic and supersonic checkpoints as interchangeable experts.
- Do not call REF2000 an untouched independent test set.
- Do not treat the three supersonic atlas realizations as IID replicates.
- Do not promote historical subsonic P4 numbers as the final harmonized comparison.
- Do not infer physical stability boundaries from the support of an atlas or reference dataset.
- Do not compare timing values without matched protocol boundaries and hardware.
- Do not claim full executable or numerical reproducibility solely from documentary integrity and file hashes.
