# Supersonic article asset master plan

## Editorial structure under review

The proposed article now contains seven main figures and three main tables:

1. `F01` — classical supersonic Kelvin–Helmholtz instability;
2. `F02` — physics-informed spectral and modal atlas;
3. `F03` — spectral prediction accuracy;
4. `F04` — complex eigenmode reconstruction;
5. `F05` — robustness and local failure structure;
6. `F06` — PINN-assisted classical shooting;
7. `F07` — accuracy and computational cost;
8. `T01` — atlas configuration and classical supervision budget;
9. `T02` — direct spectral, modal, and joint accuracy across atlas realizations;
10. `T03` — comparative method performance and computational cost.

The Supplementary Material is organized into 18 scientific families, not necessarily 18 separate figures. Panel-level specifications are in `MAIN_ARTICLE_FIGURES.md`; table definitions are in `MAIN_ARTICLE_TABLES.md`; the complete catalogue is in `ASSET_REGISTRY.csv`.

## Mandatory production contract

Every main or supplementary figure is produced by one script in two versions from one hashed intermediate-data product:

1. `REPOSITORY`, with an explicit general title;
2. `PUBLICATION`, without a general title and with the title space removed.

The two versions retain identical data, panels, panel labels, axes, units, graphical legends, colorbars, colors, normalizations, limits, and scientific annotations. Each version is exported as vector PDF, SVG, and 320 dpi PNG. PDF font embedding, SVG text retention, PNG density, label readability, clipping, and margins are validation gates. A figure is not complete until its six exports, preview, plotted-data file, caption, manifest, and validation report resolve by SHA-256.

Every table is delivered at minimum as CSV and LaTeX. The manuscript caption is stored separately from the LaTeX tabular body.

The machine-readable configuration is `FIGURE_STYLE.json`; its audited rationale and usage rules are in `FIGURE_STYLE_GUIDE.md`. These files are mandatory inputs to future figure generators.

## Evidence status established before generation

| Question | Finding | Consequence |
|---|---|---|
| Are direct neural modal fields saved? | No. Direct evaluations retain scalar S8 metrics only. Shooting `MODES_S8_GRID.npz` files are classical shooting reconstructions, not direct PINN fields. | `F04a–f` require one frozen, read-only inference/export for three preselected targets. This export is specified but not authorized or run. |
| Is a certified stability boundary available? | No global neutral boundary is certified. The 2,000-point support is explicitly an explored unstable support, and the final classical report says no new global Blumen branch certification was proved. | `F01` shows the sampled physical support but no stability boundary. A future boundary overlay is admissible only after an independent certified source is supplied. |
| Are shooting S8 outcomes available in the spectral report? | No. The spectral report ends at root/S5. Definitive S8 and joint outcomes are in the modal report. | Every `F06`/`T03` shooting aggregate must join or use both the definitive spectral and modal products. |
| Which PINN_02 fields are active? | PINN_02 is a direct complex pressure/physical-gradient model with `p_scaled` derivative parameterization. Several inherited Riccati and gate fields are not consumed by its implementation. | `F02` and `T01` must label active and inherited/no-op fields separately; see `PINN02_ACTIVE_CONFIGURATION_AUDIT.md`. |
| Why are benchmark design fields pending? | The historical design manifest retained placeholders, while the pinned runner contains the executed distributions and numerical settings. | Preserve the manifest; cite `06_MANIFESTS/BENCHMARK_DESIGN_CLARIFICATION.md` for recovered values and source hashes. |

## F04 selection freeze

The cases are selected from `04_RESULTS/REFERENCE/POINTWISE_FIX1_2000.csv` before any field export:

- **Typical:** target `667`, PINN_09, the observation nearest the median `p_rel_l2` among REFERENCE joint successes after excluding the special direct PINN_02 representation.
- **Difficult:** target `48`, PINN_01, the minimum `dp_overlap` among REFERENCE modal failures for which S5 passes.
- **PINN_02:** target `6`, the observation nearest the median `p_rel_l2` among PINN_02 joint successes.

These IDs, checkpoint hashes, reference-mode hashes, required arrays, and phase conventions are frozen in `F04_INFERENCE_EXPORT_SPEC.md`. They may not be changed after inspecting exported fields without a documented protocol amendment.

## Interpretation guardrails

- `REFERENCE` is the development-selected atlas; `SEED_2345` and `SEED_3456` are two new training realizations under the fixed routing and model contracts.
- The three atlases are not independent population samples. Pooled rates are descriptive only.
- Training domains, classical-anchor allocations, and router-assigned test regions are different objects and must use different outlines/marks.
- S5, S8, numerical root convergence, modal certification, and joint success remain separate endpoints.
- The 38 uncertified shooting reconstructions are not counted as modal failures and must remain a distinct category.
- Retrospective multi-start results reuse the three stored random single-start campaigns; orderings are not independent experiments.
- Timing panels must state hardware, warm/cold status, loading/scoring inclusions, and whether failed attempts contribute to compute.
- No smooth surface may imply evidence outside the sampled support. Interpolation is for visualization inside the convex/local support only; raw samples remain visible.

## Graphic continuity with the subsonic repository

The supersonic figures inherit the subsonic visual grammar without modifying that repository: DejaVu Sans; full-width `7.2 in`; 11 pt ticks/annotations, 12 pt legends/panel headings, 13 pt axis and panel labels; vector PDF/SVG; light gray `#d9dde2` grids; and perceptually uniform continuous maps. The requested supersonic raster standard is 320 dpi. The immutable method assignments are Direct PINN pink `#d45a9e`, PINN-seeded shooting green `#009e73`, and Random shooting blue `#0072b2`; classical references use `#111111`.

## Current authorization and production state

The Section 3 production mission authorizes read-only aggregation and visualization of frozen supersonic results. It does not authorize training, neural inference, root finding, shooting, classical recomputation, modal reconstruction, benchmarking, dependency installation, or changes to historical results. `KH_ARTICLE_SUBSONIC` remains read-only.

`F02`, `F03`, `F05`, `F06`, `F07`, `T01`–`T03`, `S01`, `S01B`, and `S01C` have been generated from existing files and passed technical and visual QA. Their catalogue status is `PRODUCED_REQUIRES_EDITORIAL_REVIEW`; technical QA is not author approval. `F04` remains `BLOCKED_INFERENCE_AUTHORIZATION`: its cases, existing scalar metrics, classical-mode inputs, and export contract are prepared, but no neural modal field was generated. The remaining supplementary families are `NOT_STARTED` unless a specific asset is listed in the registry.

## F01 production record

`F01` was generated and validated under the preceding authorization. Its repository and publication variants, six exports, exact plotted rows, scale statistics, English caption, preview sheet, automatic validation, manual visual QA, and generation manifest are under `09_ARTICLE_ASSETS/FIGURES/F01/`. Both versions resolve to the same intermediate-data SHA-256 and differ only by general-title presence and the reclaimed title margin. The Section 3 generator does not overwrite or regenerate F01; preview assembly reads its existing publication PNG only.

## Section 3 production record

The common generator is `GENERATION_SCRIPTS/generate_section3_assets.py`. It emits dual figure variants and table products from frozen CSV, JSON, and NPZ inputs only. Main and supplementary publication preview boards are under `PREVIEWS/`. The scientific audit is `../DOCUMENTATION/MANUSCRIPT_AUDITS/SECTION_03_CLASSICAL_REFERENCE_AUDIT.md`; the production hand-off is `ASSET_PRODUCTION_REPORT.md`.
