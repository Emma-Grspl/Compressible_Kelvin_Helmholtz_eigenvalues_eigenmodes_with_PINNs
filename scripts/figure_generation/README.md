# Publication figure style

All new active plotting implementations must call `apply_publication_style()`
and export through `export_publication_figure()`, or use the matching
`kh_publication.mplstyle`. The contract fixes semantic method colors, DejaVu Sans,
20 pt legends, 360 dpi PNG output, embedded TrueType PDF fonts, and title-free
publication figures.
