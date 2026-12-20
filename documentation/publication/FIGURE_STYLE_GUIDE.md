# Publication figure style guide

## Active contract

New and actively regenerated figures use DejaVu Sans through
`scripts/figure_generation/kh_publication_style.py` and
`kh_publication.mplstyle`. Publication variants contain no general title or
suptitle. Panel identifiers and scientifically necessary panel headings remain.

Typography is centralized: 18 pt axis labels, 15 pt tick labels, 20 pt legends,
2.2 pt lines, 7 pt markers, and consistent mathematical text. PNG files are
rendered at 360 dpi; PDF and SVG remain vector. PDF export uses TrueType font
embedding (`pdf.fonttype = 42`), and SVG preserves text.

## Semantic method palette

| Method | Color | Line | Marker convention |
|---|---:|---|---|
| Classical reference | `#000000` | solid | none |
| Subsonic direct PINN | `#D94F91` | dashed | circle |
| Supersonic direct PINN | `#2878B5` | dashed | circle |
| IDW initialization | `#C9A000` | dash-dot | square |
| Nearest-anchor initialization | `#29934A` | dash-dot | triangle |
| Random initialization | `#D62728` | dash-dot | cross |
| Subsonic PINN-seeded shooting | `#D94F91` | dashed | diamond |
| Supersonic PINN-seeded shooting | `#2878B5` | dashed | diamond |
| IDW-seeded shooting | `#C9A000` | dashed | square |
| Nearest-anchor shooting | `#29934A` | dashed | triangle |
| Random shooting | `#D62728` | dashed | cross |

Direct inference and seeded shooting with the same regime color must be
distinguished by markers, panels, or an explicitly documented secondary visual
encoding. Continuous physical fields use scientifically appropriate colormaps,
not the categorical method palette.

## Export and validation

The recommended API is:

```python
from scripts.figure_generation.kh_publication_style import (
    apply_publication_style,
    export_publication_figure,
)

apply_publication_style()
# create the figure without an axes title or suptitle
export_publication_figure(figure, output_stem)
```

`export_publication_figure` rejects general titles and creates PDF, PNG, and SVG
exports. The repository QA checks format triplets, PNG resolution, font embedding
markers, and registered provenance.

SVG-only active generators use `vector_export.py`, which centralizes
`rsvg-convert` discovery, PDF/PNG conversion, and PNG resolution verification.
No active converter requires macOS `sips`. The path was tested with librsvg
2.61.3 on macOS/arm64; Linux and conda installation hints are emitted when the
renderer is missing, but those platforms were not tested in this intervention.

## Historical-asset limitation

The current active collections were materialized from validated historical
PUBLICATION releases so their scientific content remains unchanged. The final
graphics audit records that many of those archived generators used legend text
below the new 20 pt contract. XML post-processing is prohibited because it can
produce clipping and misaligned legends. Those figures require true
figure-by-figure regeneration through portable adaptations of the original
plotting code before the style gate can pass.
