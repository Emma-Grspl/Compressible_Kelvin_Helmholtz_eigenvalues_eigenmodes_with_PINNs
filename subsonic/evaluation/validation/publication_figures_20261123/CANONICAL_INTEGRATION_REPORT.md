# Canonical integration report — corrected P0 and P4 figures

Status: **PASS**

## Integrated figures

- `figures/supplementary/p0_refinement_ecdf.{pdf,svg,png}`
- `figures/main/p4_method_success_and_spectral_error.{pdf,svg,png}`
- `figures/main/p4_rescoring_transitions.{pdf,svg,png}`
- title-free counterparts in `figures/article/`

The previous nine canonical exports were copied, byte for byte, to the existing `validation/publication_figures_20261123/` directory under the `previous_` prefix. Their hashes are recorded in `PREVIOUS_CANONICAL_EXPORTS_SHA256.csv`.

## Scientific sources and preserved invariants

The reproducible generator is `scripts/generate_figures/generate_corrected_p0_p4_figures.py`. It reads only the frozen 42,000-row P4 pointwise export, the frozen 21-configuration rescoring table, the frozen 2,012-row P0 refinement table, and its frozen status JSON. It runs no solver, inference, training, or evaluation campaign.

- P4 direct-reference comparison: 2,000 common TEST identifiers; direct and PINN-seeded budget 720; seed 2345 for all three methods; random budget not applicable; maximum cross-method spread in `ci_ref` exactly zero.
- P4 rescoring: 42,000 evaluations in 21 configurations; 834 total promotions; success percentages are primary and exact counts remain annotated.
- P0 refinement: 2,012 references; R0–R1 and R1–R2 retained; 30 spectral differences are exactly zero in each pairwise series and remain cumulative mass at zero rather than an artificial log-floor value.

## Editorial and reproducibility updates

Current paths and generators are recorded in `assets/full/ASSET_CATALOG.csv`, `manuscript/FIGURE_SELECTION.csv`, `manuscript/FIGURE_SELECTION_PROPOSAL.md`, `figures/article/ARTICLE_COMPARISON_INDEX.md`, and `reproducibility/REPRODUCIBILITY_MATRIX.csv`. The article comparison index includes the approved P0-05, P4-01, and P4-04 title-free variants. The exact-zero explanation removed from the P0 graphic is retained as a required manuscript-caption statement in the selection proposal.

Only modifiable publication-artifact entries were refreshed in the generated-asset and repository file manifests. No frozen scientific manifest entry was changed.

## Validation

- source hashes before and after generation: identical;
- corrected export SHA256 manifest: all entries pass;
- PNG resolution: 360 dpi;
- PDF: single-page vector exports with extractable text;
- SVG: parsed successfully;
- visual inspection: no title/panel-letter overlap, clipping, or legend collision in the six canonical/article PDFs;
- the seven pre-existing article variants outside P4-01/P4-04 were not regenerated; their current hashes remain recorded in `figures/article/audit/ARTICLE_FIGURE_MANIFEST.csv`;
- journal-specific sizing: `JOURNAL_TEMPLATE_PENDING`.
