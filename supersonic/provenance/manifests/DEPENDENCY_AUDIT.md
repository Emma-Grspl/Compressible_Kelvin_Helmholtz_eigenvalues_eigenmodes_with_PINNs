# Dependency audit

## Classification outcome

All 3,790 entries in `PORTABLE_PATH_MAP.json.exact_paths` currently classify as `PRESENT_VERIFIED` when a SHA is supplied or `PRESENT_VERIFIED` by existence where the map has no independent digest. No exact mapped target is missing. This does **not** make every historical script portable: the script must call the resolver or be launched in a reconstructed path environment.

The 51 `TRAINING_PIPELINE.json` records link checkpoints, configurations, trainer snapshots, datasets, modal indices, mode NPZs, and provenance controls. The generated `DEPENDENCY_GRAPH.json` records these edges and statically lists Python imports. `SHARED_DEPENDENCIES.json` maps 3,640 historical source paths onto 885 unique contents and explicitly states `standalone_runtime_certified: false`.

## Critical dependencies

- Selected checkpoints and both robustness initialization checkpoints are present.
- The complete spectral datasets and modal indices used by the 51 models resolve through the map.
- All 1,074 modal mode references used at supervised anchor coordinates exist and match their recorded SHA-256.
- The three restored runtime controls are `L01_N160_C`, `D_PINN_05`, and `D_PINN_07`.
- Four other pinned checkpoints retained for historical workflows are `P01_SPEC`, `P01_SPEC_PSCALED`, `P02_SPEC`, and `L04_N120_A`.
- `classical_runtime_replay.py` is in `07_SHOOTING_BENCHMARK/PIPELINE`. It imports the pinned historical package tree, validates a campaign-source SHA, loads nominal/strict reconstruction settings, and replays an existing eigenvalue rather than searching a new root.

## Status qualifications

`PRESENT_VERIFIED` means the mapped bytes are present, not that the consumer runs on macOS. PyTorch/SciPy/pandas dependencies, Linux CPU discovery, SLURM wrappers, dynamic import roots, and historical environment versions remain unvalidated locally. No environment was installed and no model or classical solver was executed.
