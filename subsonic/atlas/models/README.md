# Subsonic model registry and checkpoints

`MODEL_REGISTRY.csv` is the authoritative index for retained subsonic models,
their roles, paths, and SHA-256 identities. The directory includes the 50
canonical atlas experts and retained P1/P2 models. Checkpoints are frozen
scientific objects: do not rename, reserialize, deduplicate, or select a
replacement based on later figure inspection. Use the archived loader and
regime-specific environment for executable validation.

