# Section 3 asset production report

## Outcome

The scientific audit is available in [`DOCUMENTATION/MANUSCRIPT_AUDITS/SECTION_03_CLASSICAL_REFERENCE_AUDIT.md`](../DOCUMENTATION/MANUSCRIPT_AUDITS/SECTION_03_CLASSICAL_REFERENCE_AUDIT.md). The present production used only frozen CSV, JSON, and NPZ products already stored in `KH_ARTICLE_SUPERSONIC`. It did not run training, neural inference, root finding, shooting, classical reference computation, modal reconstruction, or a benchmark. `KH_ARTICLE_SUBSONIC` was inspected read only and was not modified. F01 was not regenerated or modified.

Technical status:

- `F02`, `F03`, `F05`, `F06`, `F07`: `PRODUCED_REQUIRES_EDITORIAL_REVIEW`.
- `T01`, `T02`, `T03`: `PRODUCED_REQUIRES_EDITORIAL_REVIEW`.
- `S01`, `S01B`, `S01C`: `PRODUCED_REQUIRES_EDITORIAL_REVIEW`.
- `F04`: `BLOCKED_INFERENCE_AUTHORIZATION`.

Technical QA does not constitute editorial approval by the author.

## Main figures

Each completed figure contains one hashed plotted-data CSV, an English caption, a provenance manifest, an automatic validation record, a manual visual-QA record, a dual-version preview, and six exports. Repository and publication variants use identical intermediate data. Publication variants have no general title and reclaim the title margin.

| Asset | Scientific content | Publication exports | Repository exports |
|---|---|---|---|
| F02 | Seventeen training contracts, routed FIX1 support, 246 unique anchors, 358 local allocations, active spectral/modal representations, supervision and physics collocations | `FIGURES/F02/publication/F02_PUBLICATION.{pdf,svg,png}` | `FIGURES/F02/repository/F02_REPOSITORY.{pdf,svg,png}` |
| F03 | Absolute errors in `c_r` and `c_i`, unsmoothed spectral ECDFs, S5 pass/fail map and exact failure components | `FIGURES/F03/publication/F03_PUBLICATION.{pdf,svg,png}` | `FIGURES/F03/repository/F03_REPOSITORY.{pdf,svg,png}` |
| F05 | S5, S8 and joint results for the three fixed atlases, local denominators, persistent and seed-dependent failures | `FIGURES/F05/publication/F05_PUBLICATION.{pdf,svg,png}` | `FIGURES/F05/repository/F05_REPOSITORY.{pdf,svg,png}` |
| F06 | Direct, PINN-seeded and random shooting outcomes, separate root/S5/modal/joint gates, and retrospective multi-start reuse | `FIGURES/F06/publication/F06_PUBLICATION.{pdf,svg,png}` | `FIGURES/F06/repository/F06_REPOSITORY.{pdf,svg,png}` |
| F07 | All-attempt latency, success-time compromise, compute per joint solution, and spectral/modal timing decomposition | `FIGURES/F07/publication/F07_PUBLICATION.{pdf,svg,png}` | `FIGURES/F07/repository/F07_REPOSITORY.{pdf,svg,png}` |

The main publication preview is `PREVIEWS/MAIN_FIGURES_PUBLICATION_PREVIEW.png`; its scalable companion is `PREVIEWS/MAIN_FIGURES_PUBLICATION_PREVIEW.svg`.

## F04 preparation

No complete F04 figure was generated. `FIGURES/F04/F04_PREPARATION.md`, `FIGURES/F04/data/F04_PREDECLARED_CASES_AND_EXISTING_METRICS.csv`, and `FIGURES/F04/F04_MANIFEST.json` freeze targets 667, 48, and 6, their existing S8 metrics, their saved classical-mode paths, and the expected neural export fields. No neural modal array exists in the stored results, and no synthetic curve was introduced.

Completion requires explicit authorization for the narrowly specified inference-only export in `F04_INFERENCE_EXPORT_SPEC.md`. That future operation must verify checkpoint and reference hashes, export the three frozen cases, and reproduce the already stored scalar S8 metrics without training or optimization.

## Main tables

Each table directory contains a machine-readable CSV, a booktabs-compatible LaTeX `tabular`, a separate English caption, and a manifest with source hashes and automatic value checks.

| Asset | Files | Principal check |
|---|---|---|
| T01 | `TABLES/T01/T01.csv`, `T01.tex`, `T01_CAPTION.md`, `T01_MANIFEST.json` | 17 experts; 246 unique coordinates; 358 local allocations; PINN_02 active direct representation separated from inherited inactive fields |
| T02 | `TABLES/T02/T02.csv`, `T02.tex`, `T02_CAPTION.md`, `T02_MANIFEST.json` | Exact totals 1929/1995/1924, 1858/2000/1858, and 1877/1996/1877 over 2,000 targets per atlas |
| T03 | `TABLES/T03/T03.csv`, `T03.tex`, `T03_CAPTION.md`, `T03_MANIFEST.json` | Exact pooled joint totals 5659, 5854, and 3079 over 6,000; 38 uncertified reconstructions kept separate |

## Section 3 supplementary assets

| Asset | Scientific content | Publication exports | Repository exports |
|---|---|---|---|
| S01 | FIX1 residuals, refinement discrepancies, matching/decay diagnostics, plus numerical-protocol, certification-criteria, and certification-statistics tables | `SUPPLEMENTARY/S01/publication/S01_PUBLICATION.{pdf,svg,png}` | `SUPPLEMENTARY/S01/repository/S01_REPOSITORY.{pdf,svg,png}` |
| S01B | Two roots at `(M, alpha)=(1.1,0.09)`, their saved modes, 35-point local continuation and 34 adjacent modal-overlap comparisons | `SUPPLEMENTARY/S01B/publication/S01B_PUBLICATION.{pdf,svg,png}` | `SUPPLEMENTARY/S01B/repository/S01B_REPOSITORY.{pdf,svg,png}` |
| S01C | Saved pressure and physical pressure-derivative fields at minimum, median and maximum sampled growth | `SUPPLEMENTARY/S01C/publication/S01C_PUBLICATION.{pdf,svg,png}` | `SUPPLEMENTARY/S01C/repository/S01C_REPOSITORY.{pdf,svg,png}` |

The supplementary preview is `PREVIEWS/SUPPLEMENTARY_PUBLICATION_PREVIEW.png`; its scalable companion is `PREVIEWS/SUPPLEMENTARY_PUBLICATION_PREVIEW.svg`.

## Validation performed

For every completed figure, the automatic report verifies:

- all six requested exports exist;
- both versions resolve to the same intermediate-data hash;
- every recorded source SHA-256 still matches;
- PDFs have a valid header, embedded font streams and font resources, and contain no raster image XObject;
- SVGs retain text;
- PNGs report 320 dpi and the expected pixel dimensions;
- plotted row counts and asset-specific totals agree with frozen evidence.

Every preview was also inspected visually for panel labels, legend readability, clipping, title removal, margins, data coverage, and color consistency. The `*_VISUAL_QA.md` files record this inspection. The generator is `GENERATION_SCRIPTS/generate_section3_assets.py`; it uses `FIGURE_STYLE.json` and the immutable method colors Direct PINN `#d45a9e`, PINN-seeded shooting `#009e73`, and Random shooting `#0072b2`.

## Difficulties and corrections

1. **F02 density.** The original six-panel specification was too dense at full width. Architecture, supervision, and collocation information were compressed into schematic panels while preserving the distinction between training rectangles, router assignment, unique coordinates, and repeated allocations. PINN_02 is shown as a direct pressure and scaled-derivative representation, not as a Riccati/gated model.
2. **F03 log errors.** Exact zero errors were preserved as a separate category rather than silently floored. Colorbar wording and panel headings were simplified after visual inspection to avoid collisions.
3. **F06 categories.** Numerical convergence, S5, certified modal/S8 status, joint success, and uncertified reconstruction are kept distinct. Multi-start panels reuse stored attempts and cumulative costs only.
4. **F07 protocol heterogeneity.** Direct timing is warm and excludes checkpoint loading/reference scoring. Shooting totals combine separately recorded components. The figure and table state these inclusions rather than reporting an unqualified speedup.
5. **S01B provenance.** The final 35-point forward continuation file and its 34 saved neighboring modal comparisons were selected. The plotted continuity diagnostic is `1-overlap`, not overlap itself, to make small discontinuities readable.
6. **S01C field meaning.** The derivative curves use saved physical `pprime`; they are not newly reconstructed from `gamma`, `kappa`, or `q`.
7. **Blumen data.** The transferred repository lacks the raw provenance-complete digitized `ci_datasets.csv` and `cr_datasets.csv`. A global redraw was therefore not fabricated. Only the qualified local evidence already present is shown.

## Editorial choices requiring review

- Whether F02 should remain a single dense figure or move the architecture/collocation schematic to Supplementary Material.
- Whether F03 should retain all failure-component annotations at final journal size.
- Whether F05 should emphasize the local expert heatmap or the parametric failure maps.
- Whether F06 should show every multi-start permutation or only the envelope plus a supplementary exhaustive table.
- Whether F07 should retain compute per joint solution in the main article given the disclosed timing-protocol differences.
- Whether S01B and S01C should remain separate supplementary figures or become one classical-branch family.

## Remaining work and blocked information

- F04 needs explicit inference-only authorization; no other authorization is implied.
- A provenance-complete global Blumen comparison needs the missing digitized contour tables or another citable frozen source.
- Other supplementary families remain `NOT_STARTED`. Much of their evidence is already summarized in F02, F05–F07 and T01–T03, but separate supplementary exports require an explicit composition decision to avoid redundant assets.
- No manuscript LaTeX file has been edited. Gate 5 integration remains pending author approval.
