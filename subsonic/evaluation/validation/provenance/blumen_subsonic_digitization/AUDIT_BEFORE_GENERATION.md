# P0 Blumen overlay — source and comparability audit

Date: 2026-11-24

## Sources found

Five raw historical CSVs were found in
`/Users/emma.grospellier/Thèse/These_PINN_KH_RT/KH_RT_Blumen/subsonic/`.
They contain 351 ordered `(Mach, alpha)` coordinates at constant temporal
growth-rate levels `omega_i = 0, 0.05, 0.10, 0.15, 0.175`.  Their exact hashes,
sizes, row counts, units, original paths, and literature attribution are
recorded in `data/literature/blumen_1970/subsonic/SOURCE_MANIFEST.csv`.

The historical image
`archive/old_assets/blumen/blumen_subsonic.png` (2967 x 1767 px, SHA256
`6bf6b17d25384a8aff1711bc56a4b7bb46a20ebf1384d5417d7f1b7c45f2613f`)
is not a publication source image: it is a post-digitization Matplotlib
replot created on 2026-03-18, one day after the CSV timestamps.  It therefore
cannot be used to infer the original curve width, picking precision, or axis
calibration.

No WebPlotDigitizer project, raw pixel-coordinate file, calibration record,
source publication page/raster, or independent repeat extraction was found in
the historical subsonic project or its associated archives.

## Classical comparison selected

The comparison uses the byte-identical historical hybrid shooting export
`results/p0/blumen_overlay_validation/subsonic_hybrid_growth_map.csv`
(SHA256 `6be3e3f0905b4dc7d0d815eac554c62305dab01e9e42e1e4b2543f0e8b495f2e`).
It is a complete 15 x 15 rectangular grid over `M in [0, 0.98]` and
`alpha in [0.02, 1]`, with 146 primary-shooting points, 23 secondary Mstab17
points, and 56 analytically stable points.  The scientific implementation is
retained in `src/classical/subsonic/hybrid_subsonic_scan.py`; its computational
logic is identical to the historical source script (the retained copy differs
only in plot language).

Positive `omega_i` contours are extracted by the plotting library's linear
interpolation on that rectangular grid.  The neutral level is not extracted
from the zero-valued stable plateau; it is represented by the analytical
boundary `M^2 + alpha^2 = 1`.  Thus both datasets use the same dimensionless
coordinates, temporal growth-rate convention `omega_i = alpha c_i`, subsonic
branch, and contour levels.

The independent existing 25 x 25 primary-shooting export is imported only for
a contour-sensitivity diagnostic.  Differences between it and the hybrid grid
combine solver-formulation and grid effects and are not treated as
digitization uncertainty.

## Digitization uncertainty decision

One historical plotting script added fixed `xerr = yerr = 0.01` without a
calibration, statistical model, or source-image measurement.  Its pre-errorbar
copy proves that this was a later display-only change.  These bars are rejected.

Because the indispensable source-image calibration is absent, horizontal and
vertical digitization uncertainty cannot be converted defensibly from pixels
to physical coordinates.  The validation overlay will therefore show all 351
coordinates without error bars.  This is preferable to conflating a solver
residual, local point spacing, or an undocumented display constant with
digitization uncertainty.

## Scientifically coherent comparison

The figure will overlay the digitized Blumen markers and classical shooting
contours in the `(M, alpha)` plane at the same five temporal growth-rate levels.
The numerical comparison is a one-sided Euclidean coordinate distance from
each digitized point to the same-level classical contour.  Growth-rate
residuals from linear interpolation are reported separately.  Neither metric
is called a digitization uncertainty or a physical uncertainty of Blumen.
