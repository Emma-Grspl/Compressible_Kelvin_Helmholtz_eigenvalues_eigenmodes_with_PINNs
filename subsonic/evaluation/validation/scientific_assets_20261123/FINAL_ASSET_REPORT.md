# Final scientific-asset report — 2026-11-23

## Outcome

The three requested phases were executed in order: existing-figure visual audit, P1/supplement finalization, then GitHub showcase generation. No training, HPC campaign, classical-solver run, full P3 reevaluation, checkpoint mutation, or scientific-classification change was performed.

The final catalogue contains 50 stable asset identifiers:

- 37 `GENERATED`
- 5 `READY`
- 6 `NEEDS_REVIEW`
- 2 `BLOCKED`

Across the three generation manifests, 106 output files are recorded and SHA256-verified: 25 scientific PDFs, 26 SVGs, 36 PNGs, 8 CSV tables and 7 LaTeX tables. The 34 core outputs include nine revised scientific PDF/SVG/PNG families, the revised workflow, and existing summary tables. The final-science manifest adds 16 figure families and five CSV/LaTeX table pairs. The showcase manifest adds 14 web assets.

## 1. Mandatory visual audit

All ten pre-existing visual families were inspected individually in their available PDF, SVG and PNG forms before regeneration. PDF pages were independently rasterized; SVG view boxes and text content were checked; high-resolution PNGs were viewed at full size.

Initial classification:

- `ACCEPTED_AS_IS`: 0
- `NEEDS_STYLE_REVISION`: 10
- `NEEDS_SCIENTIFIC_REVISION`: 0

No clipping or format corruption was found. Revision was justified by the new mandatory charter: the original figures used French or mixed-language text, fonts below the new minimums, and method colors inconsistent with classical black / PINN pink / random shooting blue / PINN-seeded shooting green. The numerical data were unchanged. Detailed decisions are in `EXISTING_FIGURE_VISUAL_AUDIT.csv`.

## 2. New P1 assets

Four source-backed P1 figure families were generated:

- `P1-01` — `figures/main/p1_seed_sensitivity`: selected eigenvalues versus the classical reference, plus a sign-safe comparison of the closest recorded trajectory error and selected-checkpoint error for seeds 1234, 2345, 3456, 4567 and 5678.
- `P1-02` — `figures/supplementary/p1_modal_errors`: frozen independent pressure, Riccati-field and core-q errors.
- `P1-03` — `figures/supplementary/p1_physics_diagnostics`: archived epoch-10,000 PDE, matching and overlap diagnostics.
- `P1-06` — `figures/supplementary/p1_training_history`: the five 20,000-row archived histories, showing total loss, predicted eigenvalue and recorded modal audit.

The detailed P1 table is available as `tables/csv/p1_seed_detailed_summary.csv` and `tables/latex/p1_seed_detailed_summary.tex`.

`P1-04` remains `NEEDS_REVIEW`. The local portable canary reconstructs a V1-compatible network for checkpoint loading, but the historical normalized V2 source and archived aligned profile arrays used by the frozen independent modal audit are absent. A visually plausible substitute profile would not be the historical scientific model and was therefore not fabricated. `P2-06` has the analogous limitation.

## 3. Supplementary scientific assets

Generated supplementary or supporting assets include:

- P0 local spectral/modal continuity over 6,789 neighbor edges and empirical refinement-estimate distributions for 2,012 references.
- P2 seed envelopes, physics-only/hybrid error ECDFs, and paired per-seed influence of classical-anchor supervision.
- P3 expert-domain/routing support, sealed-TEST error ECDFs by historical joint status, the N600–N850 post-training anchor-budget ablation, the 50-expert catalogue, and the unchanged table of 16 joint failures.
- P4 fixed-bin error maps for all three methods, the 834 rescoring promotions, 18,000 direct-versus-seeded pairs keyed by budget/seed/test_id, and budget/seed diagnostics for all 21 configurations.

Random shooting has no anchor-budget value in the frozen 21-configuration table. It is therefore included in method-level promotion and error panels but not falsely placed on a numerical anchor-budget axis.

## 4. GitHub showcase assets

After scientific QA, the following were generated in `assets/showcase/`:

- repository banner;
- revised P0→P4 workflow;
- P3 50-expert routing explainer using the exact family counts 17/24/9;
- validated-results summary card;
- four-panel README scientific overview;
- six 960×540 thumbnails derived from validated main figures.

All quantitative showcase claims are derived from frozen exports and explicitly avoid implying a new validation campaign.

## 5. Tables, catalogues and provenance

Generation scripts:

- `scripts/generate_figures/generate_core_assets.py`
- `scripts/generate_figures/generate_final_scientific_assets.py`
- `scripts/generate_figures/generate_showcase_assets.py`
- `scripts/generate_figures/update_final_asset_catalog.py`
- `scripts/verify/verify_final_assets.py`
- `scripts/verify/refresh_file_manifest.py`

SHA256 manifests:

- `assets/full/audit_exports/GENERATED_CORE_ASSET_MANIFEST.csv` — 34 entries
- `assets/full/audit_exports/GENERATED_FINAL_SCIENTIFIC_ASSET_MANIFEST.csv` — 58 entries
- `assets/full/audit_exports/GENERATED_SHOWCASE_ASSET_MANIFEST.csv` — 14 entries
- `reproducibility/FILE_MANIFEST_SHA256.csv` — refreshed working repository manifest

`assets/full/ASSET_CATALOG.csv`, `assets/full/ASSET_PLAN.md`, and `reproducibility/REPRODUCIBILITY_MATRIX.csv` were updated. The catalogue and matrix were re-imported with the spreadsheet artifact runtime and verified as 51×16 and 19×6 ranges including headers.

## 6. Validation and non-regression

`scripts/verify/verify_final_assets.py` reports `PASS` in `FINAL_ASSET_QA.json` and `FINAL_ASSET_QA.csv`:

- all 106 manifest entries match file size and SHA256;
- all 16 new scientific PDFs are one-page readable PDFs;
- all 16 new scientific SVGs have valid view boxes;
- all 16 new scientific PNGs decode successfully and have a minimum short dimension of 1,765 px;
- 720 classical TRAIN NPZ and 2,000 classical TEST NPZ remain present;
- 5 P1, 10 P2 and 50 canonical P3 joint checkpoints remain present;
- P3 remains 1,984 historical joint successes out of 2,000;
- P4 remains 42,000 rows, 834 rescoring promotions and 21 configurations.

Spectral robustness and final joint success remain distinct fields and labels throughout.

## 7. Maintained blockers

`P0-07` remains `BLOCKED`: the repository contains historical image names and provenance mentions of Blumen comparisons but no digitized source coordinates or tabulated Blumen data. No curve was reconstructed from an image.

`P4-07` remains `BLOCKED`: timing exports exist, but the master table combines direct PINN GPU latency, GPU seed latency, CPU shooting latency and partial end-to-end fields. Random and PINN-seeded shooting are CPU-timed while direct inference is GPU-timed; the protocols are not homogeneous across all three methods. No cross-device cost/precision curve was produced.

## 8. Recommended placement

Recommended main-article candidates:

- training schematics P1/P2/P3;
- P0 classical spectral landscape;
- P1 fixed-point seed sensitivity;
- P2 seed bands or selected-checkpoint branches;
- P3 atlas coverage and sealed-TEST errors;
- P3 three-family modal comparisons;
- P4 method success/error comparison;
- P4 rescoring transitions.

Recommended supplement:

- all four P1 diagnostics except the blocked profile replay;
- P0 refinement and continuity figures;
- P2 error heatmaps, ECDF and anchor influence;
- P3 routing support, error ECDF, expert/failure tables and ablation;
- P4 pointwise maps, paired comparison, budget/seed figure and 21-configuration tables.

Recommended README:

- `assets/showcase/summary_diagrams/repository_banner`;
- `assets/showcase/summary_diagrams/p0_p4_workflow`;
- `assets/showcase/summary_diagrams/p3_atlas_routing_explainer`;
- `assets/showcase/summary_diagrams/validated_results_summary`;
- `assets/showcase/previews/readme_scientific_overview` and the thumbnail set.
