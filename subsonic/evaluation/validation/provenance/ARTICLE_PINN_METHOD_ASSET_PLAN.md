# Editorial asset plan — Physics-informed spectral atlas

Audit date: 2026-11-24. No figure was regenerated or modified during this audit.

## Editorial rule

The Methods section should use only figures that explain the formulation, training pipeline, atlas geometry, or inference algorithm. Error maps, success rates, modal comparisons, and timing comparisons belong in Results or Supplementary Material. Repository paths are source paths; the Overleaf section directory may use different relative paths.

## Recommended main-text assets

| Asset | Canonical presentation version | Title-free article version | Scientific role | Audit status | Required action |
|---|---|---|---|---|---|
| `GEN-01` | `figures/main/training_schematics_p1_p2_p3.pdf` | `figures/article/training_schematics_p1_p2_p3_article.pdf` | Overview of P1, P2, and the three P3 training stages | Relevant; technically generated; editorial status `NEEDS_VISUAL_REVISION` | Before publication, change the JOINT P3 wording to state explicitly “physics + spectral `ci` + complex modal `p,q`”. Prove final-size typography after the journal template is known. Do not imply four independent losses for derived variables. |
| `P3-04` | `figures/main/p3_routing.pdf` | `figures/article/p3_routing_article.pdf` | Atlas rectangles and checkpoint-selection distribution | Relevant, but only partially fulfils the catalogued “routing flowchart” role | Either revise the caption to describe what is actually shown, or later revise the asset to display the exact candidate-chart → minimum area → normalised centre distance → chart-ID rule. Do not claim that the current plot itself demonstrates the full algorithm. |

Both assets exist in PDF/SVG/PNG form. The title-free variants are the manuscript candidates. Author approval and final journal-template sizing remain pending unless separately recorded.

### Proposed simple-English captions

**GEN-01.** *Physics-informed formulations used in P1, P2, and the subsonic P3 atlas. P1 uses only the governing equation and boundary constraints. P2 compares the same physics-only formulation with spectral and complex Riccati supervision at four classical anchors. Each P3 chart is trained in three stages: modal-field training with physics and complex pressure labels, spectral pretraining with the modal field fixed, and joint spectral, modal, and physics training.*

**P3-04.** *Subsonic atlas geometry and distribution of the selected production checkpoints. A query is restricted to charts that contain its coordinates. Overlapping charts are ordered by rectangle area, normalised distance to the chart centre, and chart identifier.*

The second sentence in the P3-04 caption is supported by code, but it should only be retained if the final figure/caption combination makes clear that the plot visualises the geometry and distribution rather than every flowchart step.

## Assets by manuscript subsection

| Subsection | Existing pertinent asset | Placement | Use |
|---|---|---|---|
| 1. Preliminary P1/P2 formulations | `GEN-01` | Main Methods | Primary schematic. `P1-01` and `P2-01` are results figures and should not be used to explain the method. |
| 2. Spectral and modal formulation | `GEN-01`; optionally `figures/main/p3_three_family_mode_comparisons.pdf` (`P3-02`) | Main Methods for GEN-01; Results/Supplement for P3-02 | The schematic can identify variables and losses. P3-02 contains real canary predictions and is evidence of output form, but it is a Results figure, not a network-definition diagram. |
| 3. Local atlas construction | `P3-04`; atlas panel of `figures/main/p3_atlas_coverage_and_test_errors.pdf` (`P3-01`) | P3-04 in Methods; P3-01 in Results | P3-04 is the least result-heavy atlas asset. P3-01 mixes geometry with TEST errors and belongs in Results. |
| 4. Training strategy | `GEN-01` | Main Methods | Use after correcting/qualifying the JOINT wording. Detailed optimiser tables are better in Supplementary Material. |
| 5. Inference and shooting refinement | no dedicated scientific method flowchart | Text or a small algorithm block | Existing `P4-01` and `P4-04` are Results figures. A new figure is not scientifically necessary; concise pseudocode is clearer. |
| 6. Evaluation and success criteria | no dedicated Methods figure required | Text/table in Methods or Supplement | Existing P3/P4 error, success, heatmap, and rescoring assets are Results. A compact criteria table is sufficient. |

## Optional supplementary assets

These assets are scientifically relevant but should not be promoted to the main Methods narrative:

- P1 optimisation diagnostics: `figures/supplementary/p1_training_history.pdf`, `p1_modal_errors.pdf`, and `p1_physics_diagnostics.pdf` where present. Their content is training/audit evidence; final-size typography still needs proof for items marked `NEEDS_VISUAL_REVISION`.
- P2 supervision diagnostics: `figures/supplementary/p2_anchor_influence.pdf`, `p2_best_error_heatmaps.pdf`, `p2_modal_error_ecdf.pdf`, and `p2_seed_bands.pdf` where present. These show effects and errors, so they belong in Results/Supplement.
- P3 diagnostics: `figures/supplementary/p3_error_ecdf.pdf` and `p3_anchor_budget_ablation.pdf`. These are performance/ablation assets.
- P4 diagnostics: `figures/supplementary/p4_paired_methods.pdf`, `p4_error_heatmaps.pdf`, and `p4_budget_seed.pdf`. These compare outcomes, not algorithms.

## Existing Results assets that must stay out of Methods claims

| Asset | Reason |
|---|---|
| `P1-01` — `figures/main/p1_seed_sensitivity.pdf` | Selected-checkpoint numerical outcome. |
| `P2-01` — `figures/main/p2_best_spectral_branches.pdf` | Performance comparison between physics-only and hybrid variants. |
| `P3-01` — `figures/main/p3_atlas_coverage_and_test_errors.pdf` | Contains sealed-TEST errors and failure locations. |
| `P3-02` — `figures/main/p3_three_family_mode_comparisons.pdf` | Contains actual model/reference comparisons for three canaries. |
| `P4-01` — `figures/main/p4_method_success_and_spectral_error.pdf` | Success and spectral-error comparison. |
| `P4-04` — `figures/main/p4_rescoring_transitions.pdf` | Post-hoc rescoring outcomes. |

## Genuine asset gaps

1. **Supersonic methods asset — blocked.** No definitive supersonic release was found, so a truthful supersonic architecture or atlas figure cannot be designed from local evidence.
2. **Exact P3 routing flow — minor gap.** The current P3-04 plot shows rectangles and selected-checkpoint distribution, but the catalog describes it as a deterministic routing flowchart. The exact runtime rule is documented in code and can be stated in text; a new figure is optional, not required.
3. **P4 algorithm flowchart — not required.** The three methods can be explained more accurately with short pseudocode. Creating another figure would duplicate the Results comparison assets.

## Catalog and generator consistency

- Catalog: `assets/full/ASSET_CATALOG.csv`.
- Editorial selection: `manuscript/FIGURE_SELECTION.csv`.
- Article variants: `scripts/generate_figures/generate_article_figures.py`.
- GEN-01 source: `scripts/generate_figures/generate_core_assets.py`, function `training_schematics`.
- P3-04 source: `scripts/generate_figures/generate_final_scientific_assets.py`, function `p3_routing`.

`ASSET_CATALOG.csv` calls P3-04 a “deterministic routing diagram”, while the current generator produces expert-domain rectangles and a checkpoint-selection distribution. This is a metadata/content `CONFLICT` to resolve at the next authorised figure revision. No figure or catalog was changed in this audit.

## Publication readiness

- Scientific data sources: available for the subsonic assets above.
- Title-free variants: available.
- Author approval: pending for GEN-01 and P3-04 in the audited editorial records.
- Journal dimensions: `JOURNAL_TEMPLATE_PENDING`.
- Final-size typography: must be checked after the target one- or two-column width is known.
