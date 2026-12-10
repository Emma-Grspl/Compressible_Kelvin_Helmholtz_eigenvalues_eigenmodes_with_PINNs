# Figure builders

`generate_core_assets.py` creates the source-backed P0/P2/P3/P4 figures, the
mandatory P1/P2/P3 training schematic, the showcase workflow, and summary
tables. It runs three read-only P3 canary inferences but never starts training,
a classical solve, or the complete TEST campaign.

Run from the repository root:

```bash
MPLCONFIGDIR=/private/tmp/kh_assets_mpl \
XDG_CACHE_HOME=/private/tmp/kh_asset_cache \
.venv/bin/python scripts/generate_figures/generate_core_assets.py
.venv/bin/python scripts/generate_figures/build_asset_catalog.py
.venv/bin/python scripts/verify/validate_generated_assets.py
```

Canonical outputs go to `figures/main`, `figures/supplementary`,
`assets/showcase`, and `tables`. Sources and validation links are registered in
`reproducibility/REPRODUCIBILITY_MATRIX.csv`.

The literature-validation overlay has its own source-verifying builder:

```bash
MPLCONFIGDIR=/private/tmp/kh_blumen_mpl \
XDG_CACHE_HOME=/private/tmp/kh_blumen_cache \
.venv/bin/python scripts/generate_figures/generate_p0_blumen_overlay_validation.py
```

It verifies all five imported Blumen CSV hashes and row counts, reads the
existing validated hybrid shooting grid, writes the main and article variants,
and regenerates the pointwise, levelwise, sensitivity, and export-hash audits.
It does not run a shooting solve. Digitization bars are intentionally omitted
because no source-image pixel calibration was found.
