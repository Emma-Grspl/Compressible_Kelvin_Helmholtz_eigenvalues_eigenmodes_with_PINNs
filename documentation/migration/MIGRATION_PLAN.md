# Kelvin–Helmholtz Repository Migration Plan

## Scope and invariants

This plan governs the copy-only migration from:

- `/Users/emma.grospellier/Documents/KH_ARTICLE_SUBSONIC`
- `/Users/emma.grospellier/Documents/KH_ARTICLE_SUPERSONIC`

to `/Users/emma.grospellier/Documents/ARTICLE_KH`.

The two source directories are immutable inputs. No training, shooting, classical reconstruction, figure generation, or scientific benchmark is part of this migration. Scientific files are copied byte-for-byte and verified against their source SHA-256. Exact duplicates are retained at every scientifically meaningful source location.

## Baseline inventory

The read-only inventory recorded 75,382 subsonic entries and 26,226 supersonic entries, including four symbolic links. It identified 52,138 copy decisions and 49,470 explicit technical exclusions. Technical exclusions are restricted to source Git metadata, the local subsonic virtual environment, Python/tool caches, bytecode, and `.DS_Store` files. Every excluded entry remains listed in the source inventory and source-to-destination mapping.

The inventory found 3,347 exact-duplicate hash groups. No duplicate is deduplicated. Twelve initial destination collisions corresponded to supplementary tables duplicated inside `FIGURES/S01/tables` and `SUPPLEMENTARY_TABLES/S01`. They are resolved by retaining the embedded copies below `embedded_in_figure/` and the official supplementary-table copies at their main destination. No destination collision remains unresolved.

## Structural mapping

The subsonic repository supplies the organizational model. Its scientific identities are retained:

- `data/` becomes `subsonic/data/`.
- `models/` becomes `subsonic/atlas/models/`.
- P1–P4 and other result trees remain below `subsonic/experiments/results/`.
- classical source code and theory move below `subsonic/classical/`.
- evaluation, validation, and reproducibility materials move below `subsonic/evaluation/`.
- article figures, supplementary figures, repository figures, plot data, and generators are separated below `subsonic/figures/`.
- original manuscript and repository documentation are retained below `subsonic/reports/`.

The supersonic numbered layout is mapped by scientific function without creating false P1/P2 equivalents:

| Source block | Destination root |
|---|---|
| `01_CHECKPOINTS` | `supersonic/atlas/checkpoints/` |
| `02_PIPELINES` | `supersonic/scripts/pipelines/` |
| `03_REFERENCES` | `supersonic/classical/references/` |
| `04_RESULTS` | `supersonic/evaluation/results/` |
| `05_ABLATIONS` | `supersonic/experiments/ablations/` |
| `06_MANIFESTS` | `supersonic/provenance/manifests/` |
| `07_SHOOTING_BENCHMARK` | `supersonic/benchmarks/shooting/` |
| `08_RUNTIME` | `supersonic/experiments/runtime/` |
| non-current `09_ARTICLE_ASSETS` | `supersonic/figures/historical/` |
| `10_MANUSCRIPT` | `supersonic/reports/manuscript_historical/` |
| `DOCUMENTATION` | `supersonic/reports/documentation/` |

`09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1` is the current canonical supersonic publication release. Its publication, repository, data, caption, table, report, and generator components are mapped into the corresponding `supersonic/figures/`, `supersonic/reports/`, and `supersonic/provenance/` branches. No file in the release is regenerated.

## Symbolic links

The three subsonic links belong to `.venv` and are excluded as local technical state. The supersonic `03_REFERENCES/REF2000_FIX1` link targets an internal source directory. Its target directory is copied normally, and the link is recreated as a relative link between the mapped destination paths. No link in the new repository may point to either source directory or to an absolute path on this Mac.

## Copy and verification procedure

1. Read `SOURCE_TO_DESTINATION_MAPPING.csv`.
2. Refuse to proceed if a destination is repeated.
3. Copy each `COPY` entry with metadata preservation and without source modification.
4. Recreate each `COPY_SYMLINK_REWRITTEN` entry only after resolving its target through the same mapping.
5. Recompute the destination SHA-256 and compare it with the inventory SHA-256.
6. Produce `COPY_VERIFICATION.csv`; any mismatch makes the migration fail.
7. Recheck every source size, modification timestamp, and SHA-256 against `SOURCE_BASELINE.json` and the source inventories.

## Portability policy

Historical files remain byte-identical. Absolute macOS and Jean Zay references are classified as execution dependencies, historical provenance, or documentary references. Portable adaptations are created only as separate files when a one-to-one correspondence is demonstrated. No scientific equation, transformation, normalization, loss, hyperparameter, tolerance, seed, routing rule, or numerical result may be changed.

## Git and Git LFS policy

The existing remote history is retained on local branch `main`. Git LFS is configured before staging. Scientific binary formats and large compressed datasets are LFS candidates; in particular, `REF2000_MODES_FULL.csv.gz` (855,530,871 bytes) must never be committed as an ordinary Git blob. A pre-push audit checks tracked paths, ignored scientific files, secret signatures, LFS pointers, and the 100 MB GitHub hard limit.

The remote repository is public and contains one initial commit on `main`. HTTPS and SSH write-authentication tests failed on 2026-12-10; therefore local construction and verification proceed, but `GITHUB_PUSH_PASS` cannot be assigned until the user supplies a valid GitHub authentication mechanism. No force push will be used.

## Stop conditions

Copying stops on any unresolved collision, missing source, source hash change, destination hash mismatch, unresolvable scientific symlink, secret finding, or attempted ordinary-Git staging of a file at or above 100 MB. Scientific ambiguity is documented rather than resolved by performance, timestamp, or filename preference.
