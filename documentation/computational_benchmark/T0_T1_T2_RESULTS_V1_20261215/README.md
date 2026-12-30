# KH computational benchmark — evidence view (2026-12-15)

Extracted without modifying the original sealed release.

- T0_HISTORICAL_AUDIT: historical timing audit and source registry snapshot. Existing T0 folders are preserved.
- T1_DIRECT_INFERENCE: original pilot outputs, all 12 task receipts, logs, source package and runtime metadata.
- T2_CLASSICAL: original subsonic fixed-root pilot, source script, and three historical pointwise CSVs (subsonic spectral and supersonic spectral/modal pipeline).
- METHOD_CLOSEOUT: original protocol and provenance reports.
- CONSOLIDATED_RESULTS: copies of the validated tables, manuscript handover and validation receipt.

Canonical asset and regeneration release: [historical_publication_releases/article_assets/releases/KH_COMPUTATIONAL_TIMING_V1/](../../historical_publication_releases/article_assets/releases/KH_COMPUTATIONAL_TIMING_V1/).
Original archives and AppleDouble metadata remain there. Historical paths inside the evidence have not been rewritten. T1 SUP_INPUTS here contains its original manifest and selection only; the full replay packet, original checkpoints and reference dependencies are external to this view. This is not a standalone benchmark execution environment. No physics calculation or training was run.


## Scope and replay boundary

The extracted evidence view is not a standalone benchmark environment. The
full supersonic replay packet, original checkpoints and classical reference
dependencies are external to this view and are listed in the method-closeout
`REMOTE_RECOVERY_REQUIREMENTS.csv` and `SOURCE_EVIDENCE_REGISTRY.json`. The
archived tables are evidence views, not new timing runs.

The historical T1 and T2 values must be read with their original populations,
hardware, warm/preloaded state, one-thread protocol, failure accounting and
component boundaries. Do not add independent medians, relabel search time as
fixed-root reconstruction, or claim an equal-accuracy end-to-end speedup.
