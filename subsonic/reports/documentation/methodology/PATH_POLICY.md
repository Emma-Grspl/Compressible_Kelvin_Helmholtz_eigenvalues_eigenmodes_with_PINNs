# Path policy

Maintained code constructs paths from the repository root with `pathlib.Path`.
Frozen manifests, scheduler files, logs, and result tables retain Jean Zay or
historical Mac paths as provenance and must not be rewritten.

The audit of current path references is recorded in
`validation/provenance/migration_20261121/PATH_REFERENCE_AUDIT.csv`. Entries
marked `HISTORICAL_PROVENANCE_PRESERVE` are documentary. A new runnable script
must not introduce an account-specific absolute path.
