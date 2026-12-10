# Repository audit

## Scope and method

The audit traversed the transferred repository without following symlinks, hashed regular files, inspected links and case-folded names, parsed portable path maps, and built dependency/model registries. Generated documentation and audit outputs are intentionally separate from frozen campaign artefacts. Run `python3 06_MANIFESTS/audit_repository.py` to refresh mechanical inventories.

## Findings

- The expected ten top-level scientific directories are present. `09_ARTICLE_ASSETS` and `10_MANUSCRIPT` were initially empty.
- The pre-documentation snapshot contained 25,637 regular files. The largest file populations are historical runtime JSON/log/NPZ/CSV artefacts.
- One symlink exists: `03_REFERENCES/REF2000_FIX1` points internally to the transferred FIX1 tree. It resolves and is not external.
- No case-insensitive path collision was found.
- Mechanical hashing identified 2,136 duplicate-content groups. These include intended checkpoint/runtime copies and repeated logs/configurations. `DUPLICATE_FILES.csv` is diagnostic only.
- `PORTABLE_PATH_MAP.json` contains 3,790 exact mappings and 17 prefix mappings. Every exact target existed at audit time.
- Historical absolute references remain widespread. Their presence is expected provenance; it also means frozen scripts are not automatically portable.
- The repository root has no `.git` directory. Release history and current files are therefore not protected by a local commit.

## Canonical locations

The 51 final weights are under `01_CHECKPOINTS/*/PINN_*/selected_checkpoint.pt`; per-model provenance is under `02_PIPELINES`; FIX1 is under `03_REFERENCES`; direct neural results are under `04_RESULTS`; shooting and timing data are under `07_SHOOTING_BENCHMARK`. `08_RUNTIME` is a historical path mirror, not the canonical article-facing interface.

## Duplicate policy

The 85 historical copies byte-identical to canonical checkpoints are valid candidates for a future storage migration, but their historical paths may be runtime dependencies. No duplicate was removed. Any future deduplication must preserve path availability, verify hashes before and after, and be separately authorized.
