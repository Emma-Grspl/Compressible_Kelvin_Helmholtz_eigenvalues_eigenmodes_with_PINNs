# Reproducibility status

## Current repository state

The repository is a byte-preserving scientific archive plus a small tested
execution path. The original migration verified source-to-destination hashes;
the later restructuring and publication closeout added active navigation,
harmonized subsonic C1 results, the final supersonic nearest-anchor release,
publication figures, and complementary validation. The migration-era statement
`SUBSONIC_HARMONIZATION_PENDING` is therefore historical and no longer describes
the active repository. The imported harmonized release is under
`subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/`.

Historical audits are preserved rather than rewritten. In particular,
`documentation/migration/FINAL_MIGRATION_AUDIT.md` accurately describes what
was and was not executed during the initial fusion. Current publication status
is recorded in `documentation/publication/FINAL_PUBLICATION_CLOSEOUT_REPORT.md`
and the professional finishing report in the same directory.

## Newly tested minimal CPU path

On 2026-12-19, a fresh virtual environment under `/private/tmp` was created
with Python 3.11.14 on macOS/arm64 and installed from
`requirements/cpu-canary-py311.txt`. The environment used PyTorch 2.1.1 and
NumPy 1.26.4. No historical environment, checkpoint, reference, or result file
was changed.

The following command passed for one frozen case per regime:

```bash
python scripts/verify/run_cpu_canaries.py --regime all
```

- Subsonic `T2000_0000`: frozen routing to `HM2_NEUTRAL2`, strict checkpoint
  load, archived metric implementation, PASS; maximum absolute numeric metric
  delta `1.1102230246251565e-15`.
- Supersonic REFERENCE target 667: frozen routing to `PINN_09`, strict
  checkpoint load, historical F04 reconstruction and acceptance tolerances,
  PASS; maximum spectral delta `2.9802322387695312e-08` against the archived
  tolerance `5e-5`, with all modal, mask, classification, grid, and alignment
  checks passing.

The non-exhaustive repository suite also passed in the clean environment:

```text
12 passed, 2 deselected
```

These are inference-only reproduction canaries. They are not new population
evaluations and do not prove full training, shooting, classical reconstruction,
benchmark, or cross-platform reproducibility.

## Minimal versus complete Git LFS materialization

Clone without automatic LFS smudging, install the tested environment, and pull
only the representative canary objects as documented in `README.md`. The four
allowlisted objects total 14,248,077 bytes (13.588025 MiB): one checkpoint and one
reference mode/label per regime. The supersonic mode is the classical reference
mode consumed by `run_cpu_canaries.py` through the `REF2000_FIX1` symlink. This total is computed from the committed LFS
pointers and is exposed by `scripts/verify/verify_tiers.py`; it is not a full
archive download. Small JSON, CSV, configuration, architecture,
and scoring sources arrive through ordinary Git.

`git lfs pull` materializes the complete current checkout. The final
publication attestation reports approximately 17 GB for its all-reference LFS
scope; the exact transfer depends on selected refs and already cached objects.
The earlier migration baseline separately verified 9,881 unique current-tree
objects totaling 5.283 GiB before later publication additions. Do not equate
either transfer-progress value with the four-object minimal example.

## Historical specifications and portability

There is no single historically certified training environment for both
regimes. The reconstructed subsonic specification remains at
`subsonic/reports/source_repository/environment.yml`; supersonic executed
configurations and dependencies remain next to their pipeline trainers and
release manifests. `requirements/cpu-canary-py311.txt` is an active, tested CPU
configuration for reading the repository and reproducing the two canaries, not
a historical lockfile.

The new canary wrapper performs only path adaptation and calls the preserved
implementations:

- `subsonic/scripts/verify/validate_local_inference.py::p3_canaries`;
- `supersonic/provenance/historical_figure_tree/historical/GENERATION_SCRIPTS/export_f04_neural_fields.py::infer_one`.

General portability remains partial. Many historical launchers retain macOS or
Jean Zay paths, scheduler assumptions, and campaign-specific dependencies. The
active figure-conversion path is portable by design and depends on
`rsvg-convert`; it was actually tested only on macOS/arm64 with librsvg 2.61.3.

## Integrity audit versus numerical reproduction

The following claims must remain separate:

1. **Migration/remote integrity:** tracked artifacts and Git LFS objects were
   hashed and remotely verified by the migration audits.
2. **Minimal installation:** the pinned practical CPU requirements installed in
   a clean Python 3.11 environment.
3. **Canary reproduction:** two existing frozen inference cases passed with the
   original acceptance logic.
4. **Campaign reproduction:** not performed in this intervention. Training,
   shooting populations, new classical solves, and timing benchmarks were not
   rerun.

## Safe verification order

1. Run `python scripts/verify/verify_tiers.py --mode metadata` and
   `python -m pytest -m metadata -q` without materializing LFS binaries.
2. Inspect `python scripts/verify/verify_tiers.py --mode canary --dry-run`,
   materialize only the four listed paths (including the symlink-resolved classical
reference mode), then run
   `python scripts/verify/run_cpu_canaries.py --regime all`.
3. Read the regime manifests before expanding scope.
4. Pull the complete LFS checkout only when an archive audit or larger archived
   workflow is explicitly required.
5. Run `python -m pytest -m figure -q` or `-m checkpoint_integrity -q` only
   with the corresponding allowlist materialized. Run `python -m pytest -q`
   only with the full materialized scientific tree;
   missing large artifacts are failures, not silent skips.

The known malformed byte-preserved historical `MANIFEST_S8.json`, unresolved
historical paths, and untested full campaign environments remain documented
limitations. No PASS is inferred for those scopes.

## Final lightweight verification on 2026-12-30

A new isolated environment was created at `/private/tmp/kh_repo_verify_20261230`
with Python 3.11.14 on macOS/arm64. The pinned metadata and CPU-canary
requirements installed successfully: pytest 9.2.0, Pillow 13.0.0, PyTorch 2.1.1,
NumPy 1.26.4, SciPy 1.17.1, pandas 3.0.6, Matplotlib 3.11.2, PyYAML 6.0.4,
and h5py 3.16.0.

A clean checkout at `/private/tmp/kh_repo_clean_20261230` was created from the
local branch with LFS smudging disabled and an isolated `.git/lfs` directory.
The metadata tier passed with `8 passed, 12 deselected` and zero LFS objects
materialized. The four committed canary objects were then materialized and
verified against their OIDs. The existing frozen CPU canaries passed with exit
code 0:

- Subsonic `T2000_0000`: maximum absolute metric delta
  `1.1102230246251565e-15`; route `HM2_NEUTRAL2`; mask size 1,938.
- Supersonic REFERENCE target 667: maximum spectral delta
  `2.9802322387695312e-08` (tolerance `5e-5`); modal metric deltas were
  `3.430073362495345e-08`, `3.773716894528434e-10`, and
  `1.4654033542171874e-10` for `p_rel_l2`, `p_overlap`, and `dp_overlap`;
  mask size 241; route `PINN_09`.

The run emitted only the historical PyTorch `TypedStorage` deprecation warning.
No training, shooting, classical solve, timing measurement or Slurm job ran.
The claim-register generator was also replayed in the clean checkout after a
single syntax correction; its 19-row CSV and JSON outputs matched the committed
register byte-for-byte.
