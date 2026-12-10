# Manuscript update guide — nearest-anchor final assets

Use only paths below `09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1/` for the nearest-anchor manuscript revision. Repository figures include a general title; publication figures omit it and reclaim the title band. Captions remain separate Markdown files.

## Required numerical replacements

- Direct pooled joint success: **5,602 / 6,000**, not the historical fixed-center-router value.
- PINN-seeded shooting pooled joint success: **5,847 / 6,000**.
- Random single-start shooting pooled joint success: **3,079 / 6,000**.
- Paired direct/hybrid transitions: **5,548 both**, **54 direct only**, **299 hybrid only**, **99 neither**; net hybrid gain **+245**.
- Direct S5/S8/joint totals: REFERENCE 1880/1991/1879; SEED_2345 1841/1991/1837; SEED_3456 1890/1991/1886.
- Hybrid S5/S8/joint totals: REFERENCE 1957/1949/1949; SEED_2345 1955/1947/1947; SEED_3456 1959/1951/1951.

## Figure and table paths

- Main figures: `FIGURES/F01` through `FIGURES/F08`; use each `publication/*_PUBLICATION.pdf` in LaTeX.
- Supplementary figures: `FIGURES/S01`, `FIGURES/S01B`, `FIGURES/S01C`.
- Main tables: `TABLES/T01` through `TABLES/T03`; captions are separate.
- Supplementary tables: `SUPPLEMENTARY_TABLES/S01` and `SUPPLEMENTARY_TABLES/S02A` through `S02D`.

## Claims to retain or avoid

State that routing selects the expert associated with the nearest eligible classical training anchor. Do not describe training rectangles as ownership cells. Do not infer a global stability boundary from FIX1, treat pooled retrainings as IID samples, or equate root convergence with physical correctness. The random multi-start campaigns are numerically unchanged and only their expert-parent labels were updated for stratification.

## Accessible repository documents containing historical routing or scores

No manuscript `.tex` source is present outside generated table fragments, so the manuscript itself was not edited. Before importing prose, review and update the historical statements in `09_ARTICLE_ASSETS/MAIN_ARTICLE_FIGURES.md`, `MAIN_ARTICLE_TABLES.md`, `ASSET_MASTER_PLAN.md`, `ASSET_DATA_DEPENDENCIES.md`, `ASSET_PRODUCTION_REPORT.md`, and the older audits under `DOCUMENTATION/MANUSCRIPT_AUDITS/`. They remain historical records and were intentionally not modified. In particular, avoid carrying forward 5,659 direct joint successes, 5,854 hybrid joint successes, the old per-expert populations, or references to `FIXED_ROUTING_2000.csv` as the publication router.
