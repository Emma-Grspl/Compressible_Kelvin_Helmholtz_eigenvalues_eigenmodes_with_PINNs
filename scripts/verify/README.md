# Active verification wrappers

The verification layer is tiered and explicit. It never fetches the complete
Git LFS archive automatically.

- `verify_tiers.py --list`: list selectors and scope.
- `verify_tiers.py --mode metadata`: run pointer-safe metadata pytest checks.
- `verify_tiers.py --mode canary --dry-run`: print the four exact LFS paths,
  OIDs and declared sizes; the current total is 14,248,077 bytes (13.588025 MiB).
- `verify_tiers.py --mode canary --check-inputs`: fail if any allowlisted file
  is absent or still an LFS pointer.
- `run_cpu_canaries.py --regime all`: call the preserved subsonic and
  supersonic frozen validators on one authorized representative case per
  regime, after the allowlist is materialized.
- `build_claim_evidence_register.py`: aggregate existing result-table rows and
  hashes into the publication claim register; it does not rescore.

`CANARY_LFS_ALLOWLIST.csv` is the human-readable allowlist. The metadata tier
uses ordinary Git paths only. Figure, checkpoint, result-table and archive tiers
are separate because they have different materialization and environment
requirements. A skipped tier is `NOT_RUN`, not a pass.

Checkpoint loading remains delegated to historical implementations. Do not load
untrusted pickle-bearing objects merely to satisfy a metadata check; verify the
trusted LFS OID first and use the regime-specific validator when execution has
been explicitly authorized.

The supersonic reference-mode entry is the `references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/points/ID0667/mode_strict.npz` object consumed by the preserved F04 canary through the `REF2000_FIX1` symlink; it is not the similarly named runtime-results mode.
