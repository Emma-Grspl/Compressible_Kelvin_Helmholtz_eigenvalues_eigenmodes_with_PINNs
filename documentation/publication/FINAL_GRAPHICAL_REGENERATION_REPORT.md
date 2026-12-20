# Final graphical regeneration report

> Historical execution record. For the current 360 dpi correction, portable
> conversion path, synchronized hashes, and final repository status, see
> `FINAL_PUBLICATION_CLOSEOUT_REPORT.md` and
> `PROFESSIONAL_REPOSITORY_FINISHING_REPORT.md`. The unresolved gates recorded
> below describe this earlier regeneration stage and are not rewritten as if
> they had passed at that time.

> Historical intermediate report. Its “PARTIAL PASS” and Git status describe
> the earlier regeneration stage and are superseded by
> `FINAL_PUBLICATION_CLOSEOUT_REPORT.md`.

## Status

**PARTIAL PASS — publication compositions and central manuscript collection are ready; the global active-tree typography gate remains blocked only by protected subsonic destinations.**

No training, inference, shooting, classical reconstruction, benchmark, or scientific rescoring was executed. All plots use frozen validated tables or vector assembly of validated publication figures.

## Initial audit and affected scope

- Initial failure: 93 active SVG copies with legend typography below 20 pt.
- Unique affected scientific figures: 31.
- Corresponding affected exports: 93 SVG, 93 PDF, and 93 PNG copies.
- Original plotting implementations involved: 7.
- Duplicate grouping used the provenance registry, effective plotting drivers, output paths, and SHA-256 identities.

## Regeneration and new compositions

- Regenerated unique legacy figures: 31/31 in the reviewed staging release.
- Reviewed staged outputs: 31 PDF, 31 SVG, and 31 PNG.
- New main compositions: 6.
- New supplementary composition: 1 physical-loss ablation figure.
- New composition outputs: 7 PDF, 7 SVG, and 7 PNG.
- All new PNG files: 360 dpi.
- All new PDFs: embedded-font marker present.
- All detected new legend artists: base size 20 pt.

The seven compositions are canonical under `figures/article/`. Their plotted intermediate tables and generation manifest are under `data/figure_sources/manuscript_compositions/`.

## Scientific content checks

- Figure 3 reproduces the authoritative canonical success counts: 1,984/2,000 subsonic and 1,879/2,000 supersonic.
- Figure 5 uses the validated scored method tables rather than rounded manuscript percentages.
- Figure 6 separates online timing scopes, spectral/root and modal components, CPU allocation, GPU allocation, and partial supersonic classical attribution.
- S5 uses the frozen `KH_P9_FINAL_SCORING_V1` population: 468 subsonic and 725 supersonic paired predictions.
- Unsampled supersonic regions are explicitly not classified as stable.
- No global supersonic stability boundary or globally dominant-branch claim was introduced.

Figure 4 has one documented compatibility limitation: the archived subsonic source compares pressure and transverse velocity, whereas the archived supersonic source compares pressure and physical pressure derivative. A new subsonic derivative prediction was not generated because that would require prohibited inference. The current manuscript caption must therefore be reviewed before replacing its existing block.

## Visual inspection

All 31 regenerated unique legacy figures were rendered from PDF and inspected through four contact sheets. Dense figures were enlarged and regenerated where required. The F06 shared legend was repositioned after an overlap was found. All seven new compositions were rendered and individually inspected; the S5 legend and qualification annotation were moved away from plotted data after inspection.

Checks covered legends, axes, ticks, colorbars, mathematical notation, panel order, clipping, whitespace, annotations, scientific colors, data visibility, coordinate conventions, and logarithmic scales.

## Central manuscript collection

`assets_article/` now follows the current manuscript structure and contains:

- 39 scientific figures;
- 39 PDF, 39 SVG, and 39 PNG files;
- 16 README files;
- no numerical tables, JSON, plotting scripts, or temporary files.

The previous untracked 151-file collection was moved recoverably to `/private/tmp/article_kh_assets_article_pre_reorg` before replacement.

Main article:

1. `section_03_classical_reference_solutions/`: classical landscapes and supports.
2. `section_04_physics_informed_spectral_atlas/subsection_04_02_atlas_construction_and_routing/`: combined atlas geometry plus both individual layouts.
3. `section_05_results/subsection_05_02_atlas_accuracy_robustness_and_continuity/`: accuracy maps and eigenmodes.
4. `section_05_results/subsection_05_03_independent_generalization_and_shooting/`: five-method comparison.
5. `section_05_results/subsection_05_05_computational_efficiency_and_construction_costs/`: computational performance.

Supplementary material is organized under S1 through S6, including a non-empty S5 backed by the frozen physical-loss ablation release.

## Provenance and synchronization

- Active figure registry: `data/figure_sources/figure_provenance_registry.csv`.
- Classified legacy identities: 47/47.
- New composition registry entries: 21 exports.
- Obsolete pre-reorganization asset rows preserved in `data/figure_sources/historical_article_asset_registry_pre_reorganization.csv`.
- Central copy manifest: `data/figure_sources/manuscript_asset_sync_manifest.csv`.
- Central copies verified byte-for-byte: 117/117.
- Machine-readable manuscript mapping: `data/figure_sources/manuscript_figure_mapping.csv`.
- Integration guide: `documentation/publication/ARTICLE_FIGURE_INTEGRATION_GUIDE.md`.
- LaTeX snippets: `documentation/publication/ARTICLE_FIGURE_LATEX_ENVIRONMENTS.md`.

## Final active-tree audit

Current global active collection:

- 140 PDF, 140 SVG, and 140 PNG files;
- PNG >=360 dpi: PASS;
- PDF embedded-font marker: PASS;
- 20 pt legends: **FAIL for 38 SVG copies**.

The remaining 38 failures are exactly two active copies of 19 regenerated subsonic figures, all under `subsonic/figures/{main,supplementary,article}`. The reviewed regenerated counterparts already pass in staging and in the central manuscript collection. Propagation into the protected subsonic active tree was not performed because the approval gate rejected that write. No failure was hidden or excluded from the audit.

Cross-regime and supersonic propagation is complete: 12 affected figures, 72 PDF/SVG/PNG exports, all SHA-256 synchronized.

## Preservation and tests

- Refreshed inventory records: 62,312.
- Baseline scientific records checked: 61,792.
- Missing baseline artifacts: 0.
- Baseline hash mismatches: 0.
- Scientific preservation: PASS.
- Scientific computation performed by the inventory: false.

The first post-reorganization test run reported 11 passes and two expected index failures: obsolete central asset paths and the stale post-restructuring inventory. Both indexes were then corrected. A second exhaustive run was not claimed as complete because its long hash phase exceeded the bounded command window. The previously recorded pre-graphics exhaustive result remains 13/13; a final 13/13 claim is deliberately withheld pending the last subsonic synchronization and one bounded final run.

## Reproducible commands

```bash
env PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/article_kh_mplconfig \
  /Users/emma.grospellier/Documents/KH_ARTICLE_SUBSONIC/.venv/bin/python -B \
  scripts/figure_generation/generate_manuscript_compositions.py --figure all

/Users/emma.grospellier/Documents/KH_ARTICLE_SUBSONIC/.venv/bin/python -B \
  scripts/figure_generation/sync_manuscript_assets.py --allow-existing

python3 -B scripts/figure_generation/sync_reviewed_regenerated_outputs.py

env PYTHONDONTWRITEBYTECODE=1 \
  /Users/emma.grospellier/Documents/KH_ARTICLE_SUBSONIC/.venv/bin/python -B \
  scripts/repository/audit_graphics.py
```

## Git publication status

No commit, staging operation, or push was performed. The repository remains dirty with the earlier restructuring, pre-existing user changes, and this graphical work. Publication is blocked until the 38 protected subsonic copies are synchronized, the global graphical audit passes, the final bounded test run passes, and Git LFS integrity is rechecked.
