# P0 Blumen overlay validation — final provenance report

Date: 2026-11-24  
Status: `PASS_WITHOUT_DIGITIZATION_ERROR_BARS`  
Author approval: pending  
Journal template: pending

## 1. Imported historical sources

Five files were copied byte-for-byte from
`/Users/emma.grospellier/Thèse/These_PINN_KH_RT/KH_RT_Blumen/subsonic/`
to `data/literature/blumen_1970/subsonic/digitized_isolines/`:

| File | Points | `omega_i` | SHA256 |
|---|---:|---:|---|
| `0.00.csv` | 74 | 0 | `375c86253ed67a88c529ee68bb36eb179572bd934a0422689d3a359dc7e2bc6d` |
| `0.05.csv` | 104 | 0.05 | `7f60bb3df9a4884998518b4e03007ad95c4c0e05ee0c85416d4190154e5a93c3` |
| `0.10.csv` | 97 | 0.10 | `83982acb9e59f3401cb25ec0f97a66f0557eaa3098ef83c62246d6f31e5fd074` |
| `0.15.csv` | 48 | 0.15 | `beb4502934d9722266f48bf1f01a8867e9b78cf65f47facb79337c2cfe8ebf68` |
| `0.175.csv` | 28 | 0.175 | `f871c762c5a9b2681c9247f100e42a45db945feedeebfcd8f4aa5f06361da6f7` |

All five `cmp` checks passed, all source/destination hashes and sizes agree,
and the total remains 351 coordinates.  No header or coordinate was added to
the raw files.  The format is semicolon-delimited with decimal commas; the two
dimensionless columns are `Mach` and `alpha`, and the filename encodes the
constant temporal growth rate `omega_i`.

These are historical digitized coordinates, not original numerical tables
from Blumen.  The associated sources are W. Blumen, *Journal of Fluid
Mechanics* 40 (1970), 769–781, and W. Blumen, *Journal of Fluid Mechanics* 71
(1975), 305–316.  Full file-level provenance is in
`data/literature/blumen_1970/subsonic/SOURCE_MANIFEST.csv`.

## 2. Classical comparison and numerical provenance

The final overlay reuses the existing validated hybrid shooting export,
imported byte-identically as
`results/p0/blumen_overlay_validation/subsonic_hybrid_growth_map.csv` (SHA256
`6be3e3f0905b4dc7d0d815eac554c62305dab01e9e42e1e4b2543f0e8b495f2e`).
It contains a complete 15 x 15 grid: 146 primary-shooting results, 23 secondary
Mstab17 results near difficult regions, and 56 analytically stable entries.

The retained solver implementation is
`src/classical/subsonic/hybrid_subsonic_scan.py`.  Its computational logic is
identical to the historical source used with the imported grid; only historical
plot-language strings differ.  No new shooting calculation was run.

Positive contours at `omega_i = 0.05, 0.10, 0.15, 0.175` are extracted using
linear interpolation on the rectangular grid.  The neutral reference is the
analytical boundary `M^2 + alpha^2 = 1`, avoiding an ill-defined contour of the
zero-valued stable plateau.  Both datasets use dimensionless `(M, alpha)`, the
temporal convention `omega_i = alpha c_i`, and the subsonic branch.

An existing independent 25 x 25 primary-shooting grid is copied separately for
sensitivity tests only.  It is not substituted for the validated hybrid grid.

## 3. Digitization-uncertainty audit

No original publication raster/page used for point picking was found locally.
The file `archive/old_assets/blumen/blumen_subsonic.png` is a 2967 x 1767 pixel
post-digitization Matplotlib reconstruction created after the CSVs, not the
source image.  No pixel-coordinate export, WebPlotDigitizer project, axis
calibration, curve-width record, or independent repeat extraction was found.

The three requested contributions therefore cannot be estimated defensibly:

- curve thickness in the publication image: `NOT_TESTED` because the source
  image is absent;
- point-placement variability: `NOT_TESTED` because no repeat picking or raw
  pixels exist;
- axis-calibration uncertainty: `NOT_TESTED` because calibration anchors and
  source pixels are absent.  Any such calibration error would also be
  correlated across points, not an independent bar per marker.

The historical script
`reconstruct_blumen_subsonic_shooting.py` added fixed `xerr = yerr = 0.01`
without a source-image measurement or statistical definition.  A preserved
pre-errorbar copy shows this was a later presentation change.  The constant is
rejected and no error bars are plotted.  Solver-minus-Blumen residuals and
local point spacing are also not relabeled as digitization uncertainty.

Consequently the observed deviations cannot be tested for compatibility with
digitization uncertainty.  The overlay is a direct literature comparison, not
proof of solver exactness and not a measurement of Blumen's physical
uncertainty.

## 4. Quantitative comparison

The primary geometric metric is the one-sided Euclidean distance in the raw,
dimensionless `(M, alpha)` plane from each digitized point to the same-level
classical contour.  It is not a growth-rate error and not an uncertainty.

Across all 351 points:

- mean distance: `0.0031554954`;
- median distance: `0.0025177431`;
- 95th percentile: `0.0081660171`;
- maximum distance: `0.0165570517`.

For the 277 positive-level points only, the mean contour distance is
`0.0033057256`.  The separate mean absolute growth-rate residual obtained by
linear interpolation of the shooting field at those points is `0.0012746455`.
The neutral level is assessed geometrically against the analytical boundary,
not by interpreting a stable-region zero plateau as a unique isoline.

| `omega_i` | points | mean contour distance | p95 contour distance | max contour distance |
|---:|---:|---:|---:|---:|
| 0 | 74 | 0.00259315 | 0.00657900 | 0.00878109 |
| 0.05 | 104 | 0.00304492 | 0.00804177 | 0.01655705 |
| 0.10 | 97 | 0.00251950 | 0.00701185 | 0.00942640 |
| 0.15 | 48 | 0.00418171 | 0.00871824 | 0.01169719 |
| 0.175 | 28 | 0.00549647 | 0.01139177 | 0.01567930 |

The hybrid-15 versus primary-25 symmetric mean contour distances range from
`0.001477` to `0.003286`, with symmetric Hausdorff distances from `0.005371`
to `0.009115`.  This is a combined solver/grid sensitivity.  Independently
downsampling the 25 x 25 primary map to 13 x 13 gives symmetric mean distances
from `0.002251` to `0.004841` and Hausdorff distances from `0.008831` to
`0.011509`; this is a grid-coarsening diagnostic.  Neither diagnostic is a
digitization error bar.

Complete pointwise, per-level, and sensitivity tables are in
`validation/scientific/p0_blumen_overlay_validation/`.

## 5. Figure generation and exports

The single reproducible builder is
`scripts/generate_figures/generate_p0_blumen_overlay_validation.py`.  It
verifies all imported hashes and cardinalities before reading the data, checks
both shooting-grid hashes and shapes, computes the diagnostics, and generates
the main and article variants from the same plot function.  The sole scientific
difference between variants is absent: only the main title is toggled.

Main version with title:

- `figures/main/p0_blumen_overlay_validation.pdf`
- `figures/main/p0_blumen_overlay_validation.svg`
- `figures/main/p0_blumen_overlay_validation.png`

Article version without title:

- `figures/article/p0_blumen_overlay_validation_article.pdf`
- `figures/article/p0_blumen_overlay_validation_article.svg`
- `figures/article/p0_blumen_overlay_validation_article.png`

Both PDFs are single-page vector exports.  Both PNGs report 360 x 360 dpi; the
main raster is 2307 x 1881 px and the article raster is 2192 x 1812 px.

## 6. Validation and integration

- `PASS`: five source files byte-identical after import; 351/351 coordinates
  parsed and retained, including the slight digitization excursions outside
  `[0,1]`, which remain visible on the axes.
- `PASS`: five requested contour levels present; positive levels from the
  hybrid grid and neutral boundary from the analytical relation.
- `PASS`: source and shooting hashes enforced by the generator.
- `PASS`: PDF, SVG, and 360-dpi PNG produced for both variants.
- `PASS`: two consecutive clean generator runs produced identical SHA256 for
  all six exports; PDF timestamps are omitted and the SVG hash salt/date are
  fixed by the builder.
- `PASS`: PDFs rendered with Poppler and visually inspected; no clipping,
  overlap, missing glyphs, or legend obstruction found.
- `PASS`: article PDF/PNG inspected with no main title.
- `PASS`: asset catalogue, figure-selection table/proposal, article index,
  reproducibility matrix, article manifest, and export manifest updated.
- `PASS`: no existing frozen result, checkpoint, scientific manifest, or
  historical source was overwritten; all new scientific inputs live in new
  provenance-specific paths.
- `PASS`: no training, parameter-space campaign, web lookup, commit, or
  publication action was performed.
- `NOT_TESTED`: calibrated digitization uncertainty, for the source-data
  reasons detailed above.

The prior blocker report is retained as the historical pre-import audit.  Its
missing-source blocker is resolved; its warning about undocumented error bars
remains valid.
