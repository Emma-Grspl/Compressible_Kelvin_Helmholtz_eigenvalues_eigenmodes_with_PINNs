# Historical digitized Blumen subsonic contours

This directory contains byte-identical copies of five historical CSV files
from `/Users/emma.grospellier/Thèse/These_PINN_KH_RT/KH_RT_Blumen/subsonic/`.
They are digitized coordinates from published contour figures, not numerical
tables supplied by Blumen and not outputs of this repository's solver.

The raw files have no header and use a semicolon delimiter with decimal commas.
Column 1 is the dimensionless Mach number `M`; column 2 is the dimensionless
wavenumber `alpha`.  The filename gives the temporal growth-rate contour
`omega_i`.  The five files contain 351 points in total and must remain
byte-identical to the paths recorded in `SOURCE_MANIFEST.csv`.

Publication sources:

- W. Blumen, “Shear layer instability of an inviscid compressible fluid,”
  *Journal of Fluid Mechanics* 40 (1970), 769–781.
- W. Blumen, “Shear layer instability of an inviscid compressible fluid.
  Part 2,” *Journal of Fluid Mechanics* 71 (1975), 305–316.

No original publication raster/page, digitizer project, pixel coordinates,
axis-calibration record, curve-width measurement, or repeat-picking record was
found with these CSVs.  Consequently these files do not support defensible
digitization error bars.  The constant `+/- 0.01` used by one later historical
plotting script is undocumented and is intentionally not propagated.
