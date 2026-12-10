# Final migration audit

## Executive outcome

The two Kelvin–Helmholtz source workspaces were inventoried read-only, copied into `/Users/emma.grospellier/Documents/ARTICLE_KH`, reorganized by scientific role, and verified byte-for-byte. The original source directories were then independently re-read and found unchanged.

The unified repository is complete locally and committed on branch `main`. Remote publication is incomplete because no usable GitHub HTTPS credential or SSH key is available in this session. The normal push failed before any Git or Git LFS object was transferred. The local repository is ready to push after authentication.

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

## Validation results

- Source-to-destination SHA verification: 52,137/52,137 regular files passed.
- Source-directory recheck: 101,608/101,608 inventoried entries passed with no hash, size, type, mtime, or symlink-target change.
- Static checks parsed 4,059 CSV files, 23,354 JSON files, and 2,651 Python files.
- Archive checks covered 10,191 NPZ, one ZIP, three TAR.GZ, and one CSV.GZ archive.
- Secret scan: zero high-confidence findings.
- Symlink scan: one repository symlink, internal and valid.
- One byte-preserved historical JSON file is syntactically malformed: `supersonic/experiments/runtime/WORK/KH_SUP_MEGA_EVAL_V1_20261130/S8_24_CHECKPOINTS_V1/MANIFEST_S8.json` at line 89. It was not silently repaired.

No training, inference, shooting, optimization, classical reconstruction, modal reconstruction, figure generation, or numerical benchmark was executed.

## Git and Git LFS

| Measure | Result |
|---|---:|
| Final tracked paths after the audit commit | 52,173 |
| Git LFS paths | 10,754 |
| Unique current LFS objects | 9,881 |
| Unique current LFS object volume | 5,672,643,428 bytes (5.283 GiB) |
| Missing local LFS objects | 0 |
| LFS pointer verification | PASS |
| Local `git lfs fsck` | PASS |
| Files at or above 100 MiB outside LFS | 0 |

Exact duplicates remain as separate scientific paths, while Git LFS content-addressing stores identical bytes once. This storage-level deduplication does not remove any repository path.

The GitHub/LFS account quota could not be inspected without authenticated billing access. No purchase or billing change was attempted.

## Remote state and push attempt

- Remote URL: `https://github.com/Emma-Grspl/Compressible_Kelvin_Helmholtz_eigenvalues_eigenmodes_with_PINNs.git`
- Visibility observed through the public API: public.
- Default branch observed: `main`.
- Preserved initial remote commit: `deb407d85d84774b153f7ae9abc5020ee089dbc8d`.
- Local migration-content commit: `6a95b3393af7960e85897a0733d67d4a0eb66691`.
- Audit commit: the commit containing this report is the current local `HEAD`; a commit cannot embed its own hash without changing that hash.
- Push mode attempted: normal `git push origin main`, never force.
- HTTPS dry-run result: invalid username or token.
- SSH authentication result: permission denied (public key).
- Final normal push result: `could not read Username for 'https://github.com': Device not configured`.
- Remote Git transfer: not started.
- Remote Git LFS transfer: not started.
- Branch-protection state: not confirmed without authenticated repository access.

All 52,173 paths that remain local-only are listed exhaustively in `GITHUB_UNSAVED_FILES.csv`, with storage class and reason. No file is represented as remotely backed up.

## Required status declarations

- `DOCUMENTARY_INTEGRITY_PASS`
- `SCIENTIFIC_ARTIFACT_INTEGRITY_PASS`
- `SOURCE_DIRECTORIES_UNCHANGED`
- `PORTABILITY_PARTIAL`
- `GITHUB_PUSH_PARTIAL`
- `GIT_LFS_PARTIAL`
- `NUMERICAL_REPRODUCIBILITY_NOT_RETESTED`
- `SUBSONIC_HARMONIZATION_PENDING`

`GIT_LFS_PARTIAL` means local pointer preparation, object presence, and fsck passed, but no remote LFS object was transferred or independently retrieved. `GITHUB_PUSH_PARTIAL` means the complete verified repository exists and is committed locally, but the remote still contains only its preserved initial state.

## Canonical and pending scientific status

The supersonic `NEAREST_ANCHOR_ASSETS_V1` release remains the current publication authority. Its 5,602/6,000 direct, 5,847/6,000 PINN-seeded, and 3,079/6,000 random-shooting joint-success counts are indexed without replacing historical router results.

The available subsonic P0–P4 state is preserved, but historical P4 outputs are not promoted to final common-protocol results. External harmonization campaigns remain pending and must be imported in a later separately inventoried commit.

## Remaining blocker

Authenticate GitHub for this exact repository, then run a normal push from `/Users/emma.grospellier/Documents/ARTICLE_KH`. After transfer, verify the remote commit, upload every LFS object, run remote-aware `git lfs fsck`, and perform an independent clone or fetch check before upgrading the GitHub and LFS statuses to PASS.
