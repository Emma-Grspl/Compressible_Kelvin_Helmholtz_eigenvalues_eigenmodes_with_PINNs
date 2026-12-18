# Supersonic article figure style guide

## Scope and source audit

`FIGURE_STYLE.json` is the authoritative, machine-readable graphic configuration for every future main and supplementary figure. Generation scripts must read it rather than duplicate constants. This guide explains the contract and records the read-only audit used to establish it.

The following files in `KH_ARTICLE_SUBSONIC` were inspected without modification:

| Source | SHA-256 | Relevant evidence |
|---|---|---|
| `scripts/generate_figures/generate_core_assets.py` | `4a0d1c0c4beaeb37e410c81fd721dd2ff2d8e769dfd1fc245e90c20ecc01d962` | DejaVu Sans; 11–14 pt hierarchy; light-gray grids; hidden top/right spines; PDF/SVG/PNG export; PDF/PS font type 42; SVG text retained. |
| `scripts/generate_figures/generate_article_figures.py` | `3cf098f662890cd9f7aa1f3c85b9b0279eb00bd0aecbd0ed0196a11c20599165` | 7.2 in article width; title-free article adaptation; 11 pt ticks/annotations, 12 pt legends/panel titles, 13 pt axis labels; tight padding. |
| `scripts/generate_figures/generate_corrected_p0_p4_figures.py` | `80ecfa9b582b378901c6b8502f7d50aea3685e883937fd6ae4527c0dd01cc400` | Consolidated typography; 2 pt curves; method colors; panel-label placement; larger repository canvases. |
| `figures/article/EXPORT_PARAMETERS.json` | `d13c66edaca4bb070cd2376a5aefd512cc6e95b9928aaa416d274edb1e511cdd` | Export dimensions, typography hierarchy, method colors, and title-free article convention. |

The supersonic contract intentionally changes two details: panel labels are parenthesized as `(a)`, `(b)`, …, and requested PNG output is 320 dpi rather than the historical 360 dpi. No neutral curve, physical conclusion, or data transformation has been copied from the subsonic article.

## Mandatory dual-version contract

Every figure is generated twice by one script and one rendering function:

- **REPOSITORY:** contains an explicit general title.
- **PUBLICATION:** omits only the general title and reclaims its vertical space.

The two versions must use the same intermediate-data file and preserve identical panels, axes, units, color limits, colorbars, graphical legends, colors, panel labels, and scientific annotations. Short panel titles are retained when scientifically useful. A generation manifest records the intermediate-data SHA-256 once and associates it with both versions.

Each version exports a vector PDF, an SVG with text retained as text, and a 320 dpi PNG. Required validation covers output existence and hashes, PNG density and dimensions, vector PDF structure and embedded/subset font resources, SVG text, label presence, clipping, and margins.

Tables follow a parallel rule: at minimum CSV plus LaTeX, with manuscript captions stored separately from the tabular body.

## Typography and geometry

- Typeface: DejaVu Sans, including mathematical Unicode and Greek glyphs.
- Ticks and annotations: 11 pt.
- Legends and short panel titles: 12 pt.
- Axis labels and panel labels: 13 pt.
- Repository general title: 14 pt.
- Full-width publication canvas: 7.2 in. Height is composition-specific and must be recorded in the manifest.
- Panel labels: bold `(a)`, `(b)`, …, aligned consistently above the upper-left of each axes.
- Top and right spines are omitted. Remaining axes use 0.8 pt strokes.
- Grid: `#d9dde2`, 0.45 pt, opacity 0.75, behind data.
- Standard scientific curve: 2.0 pt; primary classical reference curve: 2.2 pt.
- Margins and inter-panel gaps must be explicit, identical across like panels, and validated visually. Publication output must not retain a title-shaped blank band.

## Color and marker contract

These method assignments are immutable across the asset catalogue:

| Method | Color | Default marker |
|---|---:|:---:|
| Direct PINN | `#d45a9e` | circle |
| PINN-seeded shooting | `#009e73` | square |
| Random shooting | `#0072b2` | triangle |

Classical references use `#111111`; unavailable/numerical categories use `#73777c`. Continuous fields use perceptually uniform viridis by default. Temporal-growth fields may use magma when the distinction is scientifically useful and is declared in the manifest. Color must never be the sole categorical encoding when the methods are compared directly; markers or line styles accompany it.

## Colorbars, notation, and scales

- A colorbar belongs to its panel unless several panels share exactly the same quantity and limits.
- Labels use the manuscript notation: `M`, `alpha`, `c_r`, `c_i`, and `alpha c_i`, rendered typographically as (M\), \(\alpha\), \(c_r\), \(c_i\), and \(\alpha c_i\).
- Tick precision is commensurate with the source resolution; scientific notation is used for logarithmic quantities.
- Log normalization is allowed only for strictly positive values. Exact zeros require an explicit category; no silent floor is permitted.
- Color limits, normalization, clipping, and any round-off treatment are recorded in the manifest.
- White or empty map regions must be defined in the figure annotation/caption. They must never silently imply physical stability.

## F01-specific application

F01 uses only the 2,000 stored FIX1 coordinates. It renders colored sample markers with no triangulation, interpolation, support hull, or neutral contour. White therefore means “not sampled / not certified,” not “stable.” The stored values support a linear normalization for `c_r`; all `c_i` and `alpha c_i` values are strictly positive and span factors of approximately 579 and 293, respectively, so logarithmic normalization is used for those two panels. The complete statistics and exact limits are generated beside the figure.

## Reproducibility checklist for every future figure

The figure directory must contain the generator, relative source paths and SHA-256 hashes, central-style hash, intermediate plotted data and hash, graphical parameters, provisional English caption, interpretation limits, six export paths and hashes, and machine-readable validation results. Historical scientific files are inputs only and are never overwritten.
