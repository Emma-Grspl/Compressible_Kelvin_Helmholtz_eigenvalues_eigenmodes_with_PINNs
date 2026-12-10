# Learning supersonic Kelvin–Helmholtz instability

This repository is the frozen scientific record and article-preparation workspace for a study of compressible Kelvin–Helmholtz instability on the supersonic branch. It continues the editorial and reproducibility principles used in the companion subsonic repository while remaining scientifically autonomous.

The final neural system is an atlas of 17 local experts evaluated in three realizations: the development-selected `REFERENCE` atlas and two fixed-protocol retrainings, `SEED_2345` and `SEED_3456`. These are not three independent identically distributed experiments: `REFERENCE` was selected during development. Classical evaluation uses the 2,000-coordinate REF2000 FIX1 reference, and the final method comparison contains 12,000 single-start shooting attempts.

## Verified headline results

| Atlas | Spectral S5 | Modal S8 | Joint |
|---|---:|---:|---:|
| REFERENCE | 1,929/2,000 | 1,995/2,000 | 1,924/2,000 |
| SEED_2345 | 1,858/2,000 | 2,000/2,000 | 1,858/2,000 |
| SEED_3456 | 1,877/2,000 | 1,996/2,000 | 1,877/2,000 |
| Pooled, descriptive | 5,664/6,000 | 5,991/6,000 | 5,659/6,000 |

PINN-seeded shooting achieves 5,854/6,000 joint successes (97.5667%); random single-start shooting achieves 3,079/6,000 (51.3167%). Direct warm PINN inference averages 11.356 ms, PINN-seeded shooting 1.707 s, and random shooting 19.557 s on the recorded single-thread Intel Xeon Gold 6248 runs. These timing protocols are not interchangeable with model-loading or end-to-end cold-start time.

## Scientific contract

A supervised classical anchor is an indivisible triplet: phase-speed real part, phase-speed imaginary part, and complex eigenmode at the same `(Mach, alpha)` coordinate. Static verification found 358 such allocations in each atlas, 1,074 allocations total, and no spectral/modal coordinate or value mismatch. Unlabelled physics collocations are separate.

REF2000 FIX1 is the final evaluation reference. `03_REFERENCES/REF2000_CLASSICAL_2000.csv` contains 2,000 unique coordinates and has SHA-256 `c582927eadcf6c66dac6bcfb4c6476aa18683a656a9ec1578a7ace3f0f65fdcf`. The reference was consulted during development and atlas selection; it must not be described as a never-seen independent test set.

## Repository map

- `01_CHECKPOINTS/`: 51 selected and 34 initialization checkpoints.
- `02_PIPELINES/`: per-model configurations, trainers, provenance, and content-addressed dependencies.
- `03_REFERENCES/`: FIX1 spectral table, routing, and the local full modal reference tree.
- `04_RESULTS/`: final direct neural results and robustness comparisons.
- `05_ABLATIONS/`: historical and FIX1-qualified ablation evidence.
- `06_MANIFESTS/`: frozen provenance plus the new repository, dependency, model, experiment, and result registries.
- `07_SHOOTING_BENCHMARK/`: inputs, sources, 12,000 roots, modal reconstruction, timing, and multi-start analysis.
- `08_RUNTIME/`: transferred Jean Zay runtime snapshots; historical, not a maintained source tree.
- `09_ARTICLE_ASSETS/`: reviewed article/Supplementary asset plan; final generation has not started.
- `10_MANUSCRIPT/`: reserved manuscript workspace.
- `DOCUMENTATION/`: scientific and reproducibility documentation.

Start with [PROJECT_STATUS.md](PROJECT_STATUS.md), [the scientific audit](06_MANIFESTS/SCIENTIFIC_DATA_AUDIT.md), and [the asset master plan](09_ARTICLE_ASSETS/ASSET_MASTER_PLAN.md).

## Local use and reproducibility status

The transferred results and their integrity can be inspected with the standard-library audit:

```bash
python3 06_MANIFESTS/audit_repository.py
```

This does not train, infer, shoot, or modify historical results. It refreshes derived audit inventories only. The exact historical files remain path-heavy: 3,790 exact path mappings resolve locally, but historical scripts do not uniformly invoke the resolver. Standalone runtime certification is therefore **not** claimed. Documentary reproducibility and data integrity are strong; portable inference, classical replay on macOS, and full training reproduction remain unvalidated.

No historical checkpoint, reference, result, manifest, or certification file was altered during this preparation.
