# Reproducibility status

## What this repository verifies

The migration verifies documentary and artifact integrity. Every migrated regular file was copied byte-for-byte and its destination SHA-256 was compared with the source inventory. The scientific supersonic symlink was recreated as a relative internal link and checked against its copied target. Exact duplicates and historical variants were preserved.

The complete evidence is under `documentation/migration/`, especially `SOURCE_BASELINE.json`, `SOURCE_TO_DESTINATION_MAPPING.csv`, `COPY_VERIFICATION.csv`, and `MANIFEST.json`.

## What was not rerun

No training, neural inference, optimization, shooting, classical reconstruction, modal reconstruction, figure generation, or benchmark was run during fusion. The migration therefore carries the explicit status `NUMERICAL_REPRODUCIBILITY_NOT_RETESTED`.

The repository does not claim a single environment that reproduces both regimes. It also does not claim that every historical script can be executed directly from its relocated path.

## Subsonic

The reconstructed source environment file is available at `subsonic/reports/source_repository/environment.yml`. It requests Python 3.10–3.12 with NumPy, SciPy, pandas, Matplotlib, PyYAML, PyTorch, h5py, and pytest. This is not a historical lock file.

The original source repository records prior strict checkpoint-loading and limited CPU-canary validation. Those reports and validators are preserved under `subsonic/evaluation/validation/` and `subsonic/scripts/`. They were not rerun after structural relocation. Before executing one, resolve its old paths through `documentation/migration/PORTABLE_PATH_MAP.json` or run it from a deliberately reconstructed compatible layout.

## Supersonic

Supersonic documentary integrity, checkpoint registries, FIX1 reference data, archived evaluations, and the narrowly scoped historical F04 reproduction evidence are preserved. The original source reports explicitly classify general script portability as partial and do not certify a standalone macOS classical replay or full-atlas retraining environment.

The nearest-anchor release, checkpoints, pipelines, REF2000 modes, direct outputs, shooting roots, modal scores, and timing exports are all present. Their presence does not itself certify executable replay.

## Dependencies and paths

- `documentation/migration/EXTERNAL_DEPENDENCIES.csv` distinguishes imports, environment variables, absolute paths, and execution-like path references.
- `documentation/migration/UNRESOLVED_DEPENDENCIES.csv` lists potential execution dependencies that were not validated during the static migration.
- `documentation/migration/PATH_ADAPTATIONS.csv` records the only applied path adaptation.
- Historical macOS and Jean Zay paths remain unchanged in copied files because they are part of provenance.

The large unresolved register contains repeated historical/run-specific paths and static imports. A row is not automatically proof of a currently required missing package; its `reference_context` and `resolution_status` must be read before execution planning.

## Cloning the complete scientific record

Git LFS is mandatory:

```bash
git clone https://github.com/Emma-Grspl/Compressible_Kelvin_Helmholtz_eigenvalues_eigenmodes_with_PINNs.git
cd Compressible_Kelvin_Helmholtz_eigenvalues_eigenmodes_with_PINNs
git lfs install
git lfs pull
git lfs fsck
```

Verify that LFS did not leave pointer files in place of required checkpoints or datasets before running any analysis. The final migration audit records whether the remote LFS transfer was actually completed.

## Safe verification order

1. Validate JSON syntax and CSV readability.
2. Run the migration hash verifier against `MANIFEST.json`.
3. Check Git LFS object integrity.
4. Review the unresolved dependency register for the exact script of interest.
5. Reconstruct a regime-specific environment without changing frozen source files.
6. Only after explicit authorization, run a small non-production canary appropriate to that regime.

Subsonic harmonization results must be imported as a later, separately inventoried commit when their external campaigns finish.
