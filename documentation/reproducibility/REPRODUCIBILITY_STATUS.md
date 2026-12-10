# Reproducibility status at migration

## Verified

- Complete file-level inventories of both source workspaces.
- Explicit migration decision for every regular file and symbolic link.
- Collision-free destination mapping after preserving both S01 table locations.
- SHA-256 verification of every copied regular file.
- Relative internal reconstruction of the supersonic REF2000 FIX1 link.
- Preservation of exact duplicates and historical variants.
- Static inventory of absolute paths, environment variables, Python imports, and execution-like path references.
- Git LFS availability and local repository configuration.

## Partial

- Portability: historical paths remain in frozen files; only one internal symlink was adapted.
- Dependency availability: imports and external paths were inspected statically, not executed.
- Environment reconstruction: a reconstructed subsonic environment exists; no unified lock file or fully certified supersonic macOS environment exists.
- Remote backup: authentication must succeed and every Git LFS object must be confirmed remotely before a pass can be assigned.

## Not retested

- Classical solvers.
- PINN training or inference.
- Shooting and optimization.
- Modal reconstruction.
- Figure and table generation.
- Timing benchmarks.
- Numerical scientific claims.

## Pending

- Import of the external subsonic harmonization campaigns.
- Author decisions on license, authorship, affiliations, ORCIDs, DOI, and final common-manuscript asset selection.
