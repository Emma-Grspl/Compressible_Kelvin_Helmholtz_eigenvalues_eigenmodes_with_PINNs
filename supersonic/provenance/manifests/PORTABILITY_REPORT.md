# Portability report

## What works

The path map and internal FIX1 symlink provide complete local targets for all 3,790 exact mappings. Content-addressed shared dependencies avoid relying on a single historical directory layout. `portable_paths.py` can resolve mapped paths without mutating historical files.

## What is not yet portable

Frozen scripts frequently embed `/lustre/fswork`, `/lustre/fshomisc`, `/lustre/fsstor`, or `/linkhome` paths and do not uniformly import the resolver. Runtime sources also assume Jean Zay/SLURM, Linux `/proc/cpuinfo`, environment variables such as `WORK`, and dynamically constructed package roots. A path's local existence does not prove importability or numerical reproducibility.

The final classical replay adapter is separated correctly from historical numerical sources, but its final manifest status is `standalone_runtime_certified: false`. Its numerical sources and settings are pinned; local macOS imports and SciPy/NumPy compatibility are not certified.

## Recommended portable layer

Do not rewrite historical files. Add a future `portable/` or `scripts/verify/` layer that: resolves paths from the repository root, declares a tested environment, loads checkpoints read-only, executes a small fixed canary set, and records tool/library versions plus hashes. This requires author approval because it would execute models or classical reconstruction.
