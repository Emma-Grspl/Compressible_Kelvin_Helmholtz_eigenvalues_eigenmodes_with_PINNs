# N76 exact historical anchors — V2 missing-file repair

The original V1 preparation assumed `table_anchors_N76.csv` still exists at a specific path under the Jean Zay repository. On the current cluster this file was absent. This V2 kit carries a byte-for-byte preserved, previously user-provided historical CSV (from `KH_AUDIT_local_sources.zip`, path `small_tables/Part_II/assets/pinn_supersonic/csv/anchor_budget/atlas2d_v1/table_anchors_N76.csv`), SHA256 `2c72f7ed757e8eb767914fa4868c20723b63ed9a25d3a5d0b7f5931e077ea0ab`. Before preparing it verifies the SHA256 and rejects non-identical existing repository CSVs.

There are exactly 76 rows and 76 unique historical `(Mach, alpha)` coordinates. The CSV and all splits, roles, chart membership, training flags, and other original metadata are unmodified. The V2 code changes only file acquisition and the version name; frozen P1/P2/P3 sources and all V1 outputs remain unchanged. Input file is read-only in the scientific scripts and saved with its SHA256 in `N76_INPUT_MANIFEST.json`.

IMPORTANT: CSV flags include `mach_split` train/validation/test; `usable_as_training_anchor=True` appears in only two rows in the frozen file. This is historical metadata: neither the reconstruction script nor this repair claims all 76 are training-eligible. Before wiring atlas supervision, the original dataset loader's exact use of these flags must be preserved. Do not accidentally introduce validation/test leakage.

# Recompute exact historical supersonic N76 anchors (spectral + modes)

- Reads exact 76 historical coordinates from frozen `table_anchors_N76.csv`. Does not snap to the REF2000 target grid; most old anchor coordinates do not coincide with the 2,000-point mesh.
- Reuses the frozen P1/P3 classical solver routines for three spectral settings and modal_coarse/nominal/strict reconstructions. Stores one NPZ per anchor, preserving old Mach splits and chart labels.
- Does not edit any original data, scripts, configs, chart partition, network, loss, or training run.
- A provisional PASS is local self-consistency, not proof of branch identity. Any discrepancy between historical/REF2000 predictors and selected root produces a review flag; no silent branch reassignment.
- Crucially, the historical continuous-M full-complex trainer calls `compute_losses(... modal_targets=None, include_modal=False)`. Reconstructed modes will NOT contribute to that trainer's gradients without an explicitly versioned input/loss-wiring adaptation. Do not label an unchanged historical trainer run as modal-supervised.
- There is no learning launched by this archive. A separate, strictly gated trainer adapter is necessary if the user's intent is spectral+modal supervision; model, chart, stage length, learning rates, and all other original hyperparameters must remain identical.
