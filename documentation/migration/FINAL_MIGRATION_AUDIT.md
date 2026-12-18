# Final migration audit

## Publication closeout attestation — 2026-12-18

This addendum supersedes the publication identifiers and LFS inventory counts
below for the current reorganized repository state; the earlier migration
figures remain the verified baseline for the original two-source migration.

- Verified pre-attestation local and GitHub `main` commit:
  `02cf581f40cbd2f9ee76c9ce78ee3cccc427ae74`.
- Corresponding tree: `f22b4577a024fa962824f98040add708b880e0c4`.
- Tracked paths: `62,354`.
- Current-tree LFS pointer paths: `11,647`.
- Unique current-tree LFS OIDs: `10,571`.
- Exhaustive all-reference LFS synchronization:
  `10,574/10,574`, `17 GB`, `0 B/s`, exit 0. The zero-byte transfer confirms
  that every enumerated object was already available remotely.
- Post-push `git lfs status`: no objects to push, commit, or stage.
- Post-push local `git lfs fsck`: PASS.
- `git rev-list --left-right --count HEAD...origin/main`: `0 0` before this
  documentary attestation update.
- Push mode: normal, non-force push to `origin/main`.

GitHub's hard 2 GiB limit for one LFS object required a transport-only change
for `KH_SUB_P4_PROVENANCE_20261212_V1.tar` (5,255,772,160 bytes). The original
archive remains intact locally and its remote representation consists of three
ordered LFS chunks below 2 GiB. Concatenation reproduces the original SHA-256
exactly:
`b30841cb6a9549502c58192366b32837f0b9a85f00da2b5354644eb040f8a874`.
Chunk hashes, sizes, and the reconstruction command are versioned in the
adjacent `KH_SUB_P4_PROVENANCE_20261212_V1.tar.parts/README.md`. No scientific
payload was changed or omitted.

The final attestation commit necessarily changes the commit and tree IDs. Its
post-push local/remote equality is reported in the completion handoff rather
than embedded recursively in this file.

Current closeout statuses:

- `GITHUB_PUSH_PASS`
- `GIT_LFS_VERIFIED`
- `SCIENTIFIC_ARTIFACT_INTEGRITY_PASS`
- `SOURCE_DIRECTORIES_UNCHANGED`

## Executive outcome

The two Kelvin–Helmholtz source workspaces were inventoried read-only, copied into `/Users/emma.grospellier/Documents/ARTICLE_KH`, reorganized by scientific role, and verified byte-for-byte. The original source directories were independently re-read and found unchanged.

The unified repository was published to the planned GitHub repository on branch `main` with normal, non-force pushes. The pre-attestation repository commit `9e7f30f982975a41a944569bdb8623cb94f1a62c` was read back identically through both Git transport and the GitHub API. A fresh clone with an initially empty LFS store then downloaded every LFS object referenced by `origin/main`; pointer, object, count, size, and cryptographic integrity checks all passed. This report and its updated status registers are committed and pushed in a subsequent normal attestation commit.

No billing or quota change was made, and no additional expenditure was authorized or incurred by this migration procedure.

## Source and copy counts

| Measure | Result |
|---|---:|
| Subsonic regular files in source | 75,379 |
| Supersonic regular files in source | 26,225 |
| Subsonic inventoried entries including symlinks | 75,382 |
| Supersonic inventoried entries including symlinks | 26,226 |
| Regular scientific/documentary files copied | 52,137 |
| Scientific symlinks copied and rewritten | 1 |
| Total copied entries | 52,138 |
| Regular copied files verified by SHA-256 | 52,137 |
| Copied source bytes | 7,408,417,853 bytes (6.900 GiB) |
| Explicit technical exclusions | 49,470 entries |
| Source-labeled historical files retained | 9,096 |
| Documentary/provenance files retained | 9,982 |
| Exact duplicate groups retained | 3,347 groups / 22,132 paths |
| Initial path collisions | 12, all resolved without overwrite |
| Unresolved destination collisions | 0 |

The exclusions are source Git metadata, the local `.venv`, tool/Python caches, bytecode, and `.DS_Store`. Every exclusion remains explicit in `SOURCE_TO_DESTINATION_MAPPING.csv` and `GIT_EXCLUSIONS.csv`. No scientific result, checkpoint, reference, dataset, figure, log, report, or archive was excluded merely to reduce repository size.

## Symbolic links and portability

Four source symlinks were inventoried. Three belong to the excluded subsonic virtual environment. The scientific supersonic `REF2000_FIX1` link was recreated as a relative link to the copied runtime reference directory and verified to resolve internally.

No regular historical file was altered for portability. One symlink target was adapted; its original and new hashes, exact change, and justification are in `PATH_ADAPTATIONS.csv`. Historical macOS and Jean Zay paths remain intact. The unresolved-dependency register contains 50,214 static potential-execution rows, including imports and run-specific paths that were not executed. These rows are not all confirmed missing dependencies; their context and resolution fields must be interpreted per script.

Portability status: `PORTABILITY_PARTIAL`.

## Local validation results

- Source-to-destination SHA verification: 52,137/52,137 regular files passed.
- Source-directory recheck: 101,608/101,608 inventoried entries passed with no hash, size, type, mtime, or symlink-target change.
- Static checks parsed 4,059 CSV files, 23,354 JSON files, and 2,651 Python files.
- Archive checks covered 10,191 NPZ, one ZIP, three TAR.GZ, and one CSV.GZ archive.
- Secret scan: zero high-confidence findings.
- Symlink scan: one repository symlink, internal and valid.
- One byte-preserved historical JSON file is syntactically malformed: `supersonic/experiments/runtime/WORK/KH_SUP_MEGA_EVAL_V1_20261130/S8_24_CHECKPOINTS_V1/MANIFEST_S8.json` at line 89. It was not silently repaired.

No training, inference, shooting, optimization, classical reconstruction, modal reconstruction, figure generation, or numerical benchmark was executed.

## Git and Git LFS inventory

| Measure | Result |
|---|---:|
| Tracked paths in verified pre-attestation commit | 52,173 |
| Git LFS pointer paths in that commit | 10,754 |
| Unique current LFS objects | 9,881 |
| Unique current LFS object volume | 5,672,643,428 bytes (5.283 GiB) |
| Missing local LFS objects | 0 |
| Local LFS pointer verification | PASS |
| Local `git lfs fsck` | PASS |
| Files at or above 100 MiB outside LFS | 0 |

Exact duplicates remain as separate scientific paths, while Git LFS content-addressing stores identical bytes once. This storage-level deduplication does not remove any repository path.

## Remote publication and independent verification

- Remote URL: `https://github.com/Emma-Grspl/Compressible_Kelvin_Helmholtz_eigenvalues_eigenmodes_with_PINNs.git`.
- Published branch: `main`.
- Preserved initial remote commit: `deb407d85d84774b153f7ae9abc5020ee089dbc8d`.
- Migration-content commit: `6a95b3393af7960e85897a0733d67d4a0eb66691`.
- Verified pre-attestation commit: `9e7f30f982975a41a944569bdb8623cb94f1a62c`.
- Push mode: normal `git push origin main`; no force push was used.
- First LFS transfer: `9,882/9,882` reachable objects, 5.7 GB, completed.
- Explicit completeness pass: `git lfs push --all origin main`, `9,882/9,882`, 0 B/s, confirming all enumerated objects were already present.
- Git transport SHA for `refs/heads/main`: `9e7f30f982975a41a944569bdb8623cb94f1a62c`.
- GitHub API SHA for `main`: `9e7f30f982975a41a944569bdb8623cb94f1a62c`.
- Local and independent-clone tree SHA: `19fb8b8d013b1bda1fce332184dfb0db183c7818`.
- Local and independent-clone tracked path count: `52,173`.
- Local and independent-clone LFS pointer path count: `10,754`.
- Local and independent-clone unique current LFS OID count: `9,881`.
- Independent fetch: `git lfs fetch --all origin`, exit 0, from an initially empty temporary clone store.
- Independent `git lfs fsck --objects --pointers origin/main`: PASS.
- Independently downloaded current-main LFS bytes: `5,672,643,428`, exactly matching the local inventory.
- Missing current-main LFS objects after independent fetch: `0`.

The all-reference transfer contains one additional historical object beyond the 9,881 unique OIDs in the current `main` tree. The independent physical store contained 9,882 unique objects totaling 5,674,913,978 bytes; subtracting the historical object of 2,270,550 bytes gives the exact current-main total above. Git LFS printed `9883 objects found` while enumerating all remote references, then materialized 9,882 unique physical objects. This auxiliary all-reference progress count does not affect the exact current-main verification, which was performed from the Git tree and passed `fsck` for all 9,881 current OIDs.

Commit equality, tree equality, path-count equality, complete LFS fetch, and LFS `fsck` jointly establish that no tracked scientific artifact from the verified local commit is absent from the remote repository. Detailed machine-readable evidence is stored in `REMOTE_BACKUP_VERIFICATION.json`. `GITHUB_UNSAVED_FILES.csv` now records every tracked path as remotely uploaded and verified; it is retained as a complete path-level attestation rather than an outstanding-files list.

The attestation update itself changes documentary files only. It is committed and pushed normally after the independent verification above, then the final local and remote `main` SHA and tree are compared again. Because a commit cannot embed its own hash without changing that hash, the final attestation commit SHA is reported by Git and in the completion handoff rather than self-embedded here.

## Required status declarations

- `DOCUMENTARY_INTEGRITY_PASS`
- `SCIENTIFIC_ARTIFACT_INTEGRITY_PASS`
- `SOURCE_DIRECTORIES_UNCHANGED`
- `PORTABILITY_PARTIAL`
- `GITHUB_PUSH_PASS`
- `GIT_LFS_VERIFIED`
- `NUMERICAL_REPRODUCIBILITY_NOT_RETESTED`
- `SUBSONIC_HARMONIZATION_PENDING`

`GITHUB_PUSH_PASS` means the complete verified Git tree was published by a normal push, read back with the same commit and tree IDs, and found to contain the same 52,173 tracked paths before the documentary attestation update. `GIT_LFS_VERIFIED` means all 9,881 current LFS OIDs were fetched into an independent empty store, their aggregate byte count matched, and `git lfs fsck --objects --pointers origin/main` passed.

## Canonical and pending scientific status

The supersonic `NEAREST_ANCHOR_ASSETS_V1` release remains the current publication authority. Its 5,602/6,000 direct, 5,847/6,000 PINN-seeded, and 3,079/6,000 random-shooting joint-success counts are indexed without replacing historical router results.

The available subsonic P0–P4 state is preserved, but historical P4 outputs are not promoted to final common-protocol results. External harmonization campaigns remain pending and must be imported in a later separately inventoried commit.

## Remaining limitations

- Scientific numerical reproducibility was not re-executed during migration.
- Portability remains partial because preserved historical scripts contain environment-specific paths and dependencies.
- The malformed historical `MANIFEST_S8.json` remains preserved rather than silently corrected.
- The attestation verifies repository backup integrity; it does not certify future GitHub service availability or alter repository billing settings.
