# Rollback plan

`OPERATIONS_LOG.csv` contains every move with its original path, destination,
and pre-migration SHA256. A rollback consists of processing that log in reverse
order and moving each destination back to its source only when the source is
absent and the destination SHA256 still matches `sha256_before`.

No automatic rollback command is provided: after new repository work begins,
an unattended reverse move could overwrite newer files. The log is complete
and sufficient for a guarded rollback script or manual recovery.

The original transfer manifest and transfer tool were copied byte-for-byte into
`validation/freeze_manifests` and `validation/provenance/transfer_tools`.
Their SHA256 values match the Downloads originals, and all 2,963 manifest
records were revalidated against the final canonical paths.
