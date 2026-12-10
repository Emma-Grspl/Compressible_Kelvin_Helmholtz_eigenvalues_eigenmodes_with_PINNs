# Existing figure visual audit — 2026-11-23

## Scope and method

The ten previously generated figure families were inspected individually before any regeneration. For each scientific figure, the high-resolution PNG was viewed at full resolution, the PDF was rasterized at 150 dpi and viewed independently, and the SVG structure was checked for a valid `viewBox` and retained text objects. The workflow showcase was inspected in PNG and SVG form.

All nine PDFs are single-page, unencrypted Matplotlib vector exports. All PNGs are high resolution (minimum width 2,917 px for scientific figures). All ten SVGs contain valid finite view boxes. No clipped title, axis, legend, annotation, or colorbar was found, and the three formats agree visually.

## Decision

- `ACCEPTED_AS_IS`: 0
- `NEEDS_STYLE_REVISION`: 10
- `NEEDS_SCIENTIFIC_REVISION`: 0

This decision does not invalidate the plotted scientific data. It records a mandatory style revision required by the new charter: every figure must be English-only; titles, axes, ticks, legends, and annotations must use the new minimum sizes; classical curves must be black; PINN curves pink; random shooting blue; and PINN-seeded shooting green. The existing files predate that charter and use French or mixed-language text, smaller Matplotlib defaults, and inconsistent method colors.

The exact per-figure findings and revision justifications are recorded in `EXISTING_FIGURE_VISUAL_AUDIT.csv`. Regeneration is therefore justified only as a presentation-layer change. Frozen scientific sources, checkpoints, classifications, and numerical values remain untouched.

## Scientific observations retained for revision

- The first panel of `p0_refinement_error_maps` spans a very large frozen numerical range; the revised figure must not reinterpret this as a physical uncertainty interval.
- P2 and P3 mode comparisons remain valid, but reference and PINN curves need line-style and color redundancy for grayscale reproduction.
- P4 must continue to distinguish final joint success from spectral robustness; only the visual encoding is revised.
- The workflow contains only already validated counts and must not imply an additional scientific validation.
