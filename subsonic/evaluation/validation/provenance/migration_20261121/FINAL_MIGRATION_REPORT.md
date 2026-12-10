# Final migration report

## Outcome

The structural migration is complete and SHA256-validated. Full numerical
reproduction is not declared complete: PyTorch is absent from the current
Python environment, and the P3-specific 2,000 sealed profiles were not part of
the transfer.

## 1. Resulting tree

The canonical top level is `manuscript`, `theory`, `src`, `configs`, `data`,
`models`, `results`, `validation`, `scripts`, `figures`, `tables`, `assets`,
`docs`, and `reproducibility`, plus repository metadata. Frozen campaign trees
retain their internal layout below the appropriate P0–P4 result directory.

## 2. Counts

- Original inventory before generated migration artifacts: **21,599 files**.
- Planned inventory (including the migration tool): **21,600 files**.
- Non-overwriting file moves: **21,585**.
- Planned files kept at an already canonical path: **15**.
- Scientific files lost or overwritten: **0**.
- Final files after adding migration documentation/adapters/manifests and Git
  placeholders for canonical empty directories: **21,674**
  (Git metadata excluded).

The final repository contains additional documentation, adapters, reports, and
manifests created by this migration. Git metadata is excluded from file counts.

## 3. Moves

Every old/new pair, size, SHA256, scientific category, origin, freeze status,
dependency flag, action, and justification is recorded in `MIGRATION_PLAN.csv`.
`OPERATIONS_LOG.csv` records the moves actually performed. The compact public
mapping is `reproducibility/PATH_MIGRATION_MAP.csv`.

Major mappings include:

- `experiments/P0..P4` → `results/p0..p4`;
- classical transfer NPZ → `data/classical/train` and `data/classical/test`;
- 15 selected P1/P2 checkpoints → `models/p1_best` and `models/p2_best`;
- 50 atlas-selected `joint/model_state.pt` files → `models/p3_atlas/checkpoints`;
- final Jean Zay scratch evidence → `results/uncertainty/jean_zay_final_run`;
- V1 manifests/restoration evidence → `validation/provenance`.

## 4. Duplicates

The SHA256 audit found **927 exact-content groups containing 11,985 files**.
No deduplication was performed. Different paths remain because campaign
snapshots and relative provenance can depend on them. The complete list is
`EXACT_DUPLICATES_SHA256.csv`.

## 5. Historical material

Frozen sources, manifests, scheduler files, logs, results, and absolute Jean
Zay paths were preserved byte-for-byte. They were relocated as complete
scientific groups; their internal relative layout was not flattened. Empty
legacy top-level directories were removed only after all moved files passed
SHA256 verification.

## 6. Dependency changes

- Added `src/atlas/paths.py` to resolve frozen P3 atlas references against the
  canonical model root without editing `ATLAS.json`.
- Updated the maintainable P1/P2 reconstruction tests, adapters, validation
  scripts, and HPC instructions to the new canonical paths.
- Preserved historical files containing absolute paths and classified them as
  provenance in `PATH_REFERENCE_AUDIT.csv`.

## 7. Unresolved dependencies

- PyTorch is missing locally; 15 P1/P2 checkpoint deserializations and inference
  canaries are skipped. All 65 checkpoint hashes pass; 50 P3 zip containers
  also pass CRC checks.
- The P3-specific TEST2000 profiles remain absent and are not considered
  interchangeable with the classical TEST2000 set.
- No historical environment lock exists; `environment.yml` is explicitly a
  reconstruction.

## 8. Integrity

- Jean Zay transfer manifest: **2,963/2,963 PASS** after relocation.
- Publication V1 manifest precheck: **13,283/13,283 PASS**.
- Migration plan: **21,600/21,600 PASS**, no collision or unsafe target.
- Post-move SHA256 verification: **PASS**, no frozen mismatch.
- P1/P2 model registry: **15/15 PASS**.
- P3 atlas references: **50/50 PASS**.

## 9. Local tests

- Opened 2,720 classical NPZ files: 720 TRAIN and 2,000 TEST, all with fields
  `p,q,rho,u,v,y`.
- Parsed all JSON and Python sources and opened CSV/TSV headers without error.
- Verified 115 P1/P2 modal rows, P3 1,984/2,000, P4 42,000 pointwise rows,
  834 rescored points, 21 configurations, and all three P4 method totals.
- P1/P2 reconstruction suite: 3 static tests pass; 8 runtime/evidence tests
  skip explicitly because PyTorch or optional comparison inputs are absent.

These are integrity and structural checks, not a new numerical reproduction.

## 10. Missing scientific/publication elements

- P3-specific sealed TEST profiles for equivalence review.
- Manuscript and supplementary sources.
- Author-approved `LICENSE` and author metadata for `CITATION.cff`.
- A real archive/DOI decision for the large immutable data and model artifacts.

## 11. GitHub preparation

The local Git repository is initialized on branch `main`; no commit and no
remote were created. No individual file exceeds 100 MB, but the repository is
about 2.2 GB and contains roughly 1.0 GB of classical NPZ data plus 629 MB of
models. Git LFS or, preferably, a versioned external scientific archive is
required before publication. It was not activated automatically.

## 12. Assets

All requested asset destinations exist and their conventions are documented.
Figures, tables, banners, thumbnails, diagrams, and social previews remain
`PENDING_GENERATION`. Builders should be added only after manuscript source and
the article-to-source mapping are reconciled.
