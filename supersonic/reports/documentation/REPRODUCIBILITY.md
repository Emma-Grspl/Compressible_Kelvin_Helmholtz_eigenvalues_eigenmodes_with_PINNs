# Reproducibility

The repository supports strong documentary reproduction and byte-level integrity checks. Paths are relative in the new inventories, checkpoints/configurations are SHA-pinned, and final tables are retained pointwise.

Current levels are: data integrity—verified; documentary reproducibility—verified; exploitation of frozen results—available; portable script execution—partial; macOS inference—untested; macOS classical replay—untested; training reproduction—unverified. Re-running `audit_repository.py` is safe and non-scientific. Running trainers, shooting pipelines, or inference requires separate authorization and an isolated tested environment.
