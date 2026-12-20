# Publication figure style

All new active plotting implementations must call `apply_publication_style()`
and export through `export_publication_figure()`, or use the matching
`kh_publication.mplstyle`. The contract fixes semantic method colors, DejaVu Sans,
20 pt legends, 360 dpi PNG output, embedded TrueType PDF fonts, and title-free
publication figures.

SVG conversion is centralized in `vector_export.py`. It requires the portable
`rsvg-convert` command from librsvg and writes/verifies the standard PNG `pHYs`
chunk without a macOS-specific `sips` dependency. The implementation was tested
with librsvg 2.61.3 on macOS/arm64; the design is also suitable for Linux and
conda installations that expose `rsvg-convert`.
