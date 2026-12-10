# Training pipelines

Each atlas/expert directory preserves the resolved configuration, trainer snapshot, selection record, metrics, and training history. `SHARED_DEPENDENCIES/objects/<sha256>/` is a content-addressed store for datasets, modal indices, sources, and provenance controls. Historical absolute paths are evidence, not portable entry points; use `06_MANIFESTS/PORTABLE_PATH_MAP.json` for resolution. PINN_02 and PINN_16 have non-certified exact historical schedules; see their `historical_command_evidence`.
