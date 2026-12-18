# Article figure integration guide

## Verified manuscript target

The current integration source is
`/Users/emma.grospellier/Downloads/ARTICLE_KH_PNG_VERIFIE/main.tex`. It contains
seven main-article figure calls and twenty Supplementary figure calls. All 27
calls use PNG paths. The two former PDF-extension errors and the missing
`subsonic_local_branch_continuity.png` are not present in this version.

The machine-readable 27-asset mapping is
`data/figure_sources/manuscript_figure_mapping.csv`. `assets_article/` remains
the only central collection; the manuscript `figures/...` tree is an
integration copy, not a second canonical source.

## Main figures

| No. | Manuscript path | Status |
|---|---|---|
| 1 | `figures/section_3_classical_reference_solutions/classical_spectral_landscapes_and_evaluation_supports.png` | verified |
| 2 | `figures/section_4_physics_informed_spectral_atlas/subsonic_atlas_geometry_and_modal_representations.png` | verified |
| 3 | `figures/section_4_physics_informed_spectral_atlas/supersonic_atlas_geometry_and_training_anchors_revised.png` | copy from canonical asset without the editorial `_revised` suffix |
| 4 | `figures/section_5_results/spectral_and_modal_accuracy_maps.png` | verified; canonical 1,984/2,000 and 1,879/2,000 joint counts |
| 5 | `figures/section_5_results/complex_eigenmode_reconstruction.png` | corrected twelve-panel composition, labels (a)--(l) |
| 6 | `figures/section_5_results/historical_and_independent_method_comparison.png` | verified |
| 7 | `figures/section_5_results/computational_performance_comparison.png` | verified |

The supplied manuscript still calls
`complex_eigenmode_reconstruction_light.png`. Apply the replacement in
`documentation/publication/MANUSCRIPT_INTEGRATION_PATCH.tex` so the final
twelve-panel asset is used.

## Caption corrections

`MANUSCRIPT_INTEGRATION_PATCH.tex` contains only the replacement snippets that
require scientific clarification:

- exact (a)--(l) eigenmode panel mapping, coordinates, alignment, and gauge
  limitation;
- exact representative classical-mode coordinates and archived-gauge caveat;
- definition of the Riccati `e_gamma` diagnostic;
- exact local pressure shape distance and neighbour geometry;
- distinction between 8,928 certified modes in the ECDF and 8,966 attempted
  reconstructions in the table.

The supporting definitions and implementation references are in
`ACTIVE_FIGURE_DEFINITIONS.md`.

## Integration rules

- Keep `\ifKHfigures` guards and existing LaTeX labels.
- Use PNG paths exactly as listed in the mapping CSV; PDF and SVG remain
  repository masters and review formats.
- Do not describe blank supersonic support as stable or infer a global neutral
  boundary from FIX1.
- Do not describe the subsonic companion field in the eigenmode composition as
  a pressure derivative: it is transverse velocity.
- Do not combine CPU-hours and GPU-hours.
- Keep historical, independent, attempted, successful, and certified timing
  populations distinct.
- The active captions are interpretation aids, not a new independent
  validation of the frozen scientific results.

