# T2 root-packet availability

**Version:** V1 — 2026-12-14  
**Scope:** documentary closeout and read-only preflight only. No scientific execution.

## Available locally

Two condensed primary tables cover exactly 24,000 single-start attempts: 18,000 PINN-seeded and 6,000 random. They preserve identifiers, coordinates, initial `seed_ci`, accepted `ci_pred` when certified, root flag, solve time, objective calls, optimizer-run count, integration failures and aggregate C1/scientific fields. Counts are 18,000 hybrid roots and 4,581 random roots, totaling 22,581.

## Missing for autonomous fixed-root replay

The condensed tables omit the accepted root object, `matching_y`, accepted fallback ID, accepted parameterization, raw `delta_kappa`, `delta_q`, residual norm, effective bounds/settings, detailed eight C1 checks, and per-mode file/SHA receipts. These values must not be inferred from global defaults because the accepted fallback and matching point can vary by root.

`witness.py` attests 180 hybrid and 60 random `SPECTRAL_RESULTS.jsonl` chunk paths, plus corresponding `MODAL_DIAGNOSTICS.json` files. Local release paths are broken symlinks; the provenance archive contains source code/plans but not the exhaustive JSONL packets. Status: **PARTIAL** availability, **UNVERIFIED** packet integrity.

The manifest is deliberately marked `INCOMPLETE` and `ready_for_execution=false`.
