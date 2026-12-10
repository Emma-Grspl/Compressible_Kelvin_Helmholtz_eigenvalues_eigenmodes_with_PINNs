# Editorial figure-selection proposal

Status: **WORKING MANUSCRIPT SELECTION — P0-05, P4-01, AND P4-04 AUTHOR-APPROVED; OTHER ENTRIES PENDING**

This proposal was prepared from the 50-entry asset catalogue, the final asset QA, the reproducibility matrix, and a visual inspection of all 25 available scientific PDFs and the validated showcase PNGs. It does not alter or regenerate a scientific figure. Titles remain present in every canonical figure.

The machine-readable companion, `manuscript/FIGURE_SELECTION.csv`, covers all 50 catalogue entries and records the exact available path, proposed placement, review classification, scientific purpose, sources, generator, overlaps, observed quality, and future adaptation.

## Editorial principle

The main sequence should move once through the scientific argument:

1. establish the classical reference domain (P0);
2. show fixed-point physics-only sensitivity (P1);
3. demonstrate parametric generalization and the effect of hybrid supervision (P2);
4. explain and validate the 50-expert atlas (P3);
5. compare direct PINN, PINN-seeded shooting, and random shooting without making a cost claim (P4).

Validation detail, distributions, training histories, long tables, and paired diagnostics remain supplementary. Repository communication graphics remain showcase-only and are not scientific evidence.

## Proposed main figures

| Order | Asset | Scientific title | Canonical file | Role in the argument | Review state |
|---:|---|---|---|---|---|
| 1 | GEN-01 | Training and evaluation protocols for P1, P2, and P3 | `figures/main/training_schematics_p1_p2_p3.pdf` | Defines inputs, losses, supervision, atlas stages, and TEST isolation. | NEEDS_VISUAL_REVISION |
| 2 | P0-01 | Classical spectral landscape on the sealed TEST set | `figures/main/p0_classical_spectral_landscape.pdf` | Establishes the subsonic domain and classical growth-rate structure. | ACCEPTED_FOR_REVIEW |
| 3 | P1-01 | P1 fixed-point seed sensitivity and checkpoint selection | `figures/main/p1_seed_sensitivity.pdf` | Shows that checkpoint and initialization sensitivity remains visible at the fixed point. | ACCEPTED_FOR_REVIEW |
| 4 | P2-01 | P2 physics-only and hybrid spectral branches | `figures/main/p2_best_spectral_branches.pdf` | Shows generalization along the branch and the effect of four classical anchors. | ACCEPTED_FOR_REVIEW |
| 5 | P3-04 | P3 atlas routing support and checkpoint-selection distribution | `figures/main/p3_routing.pdf` | Explains the deterministic expert-domain structure before reporting performance. | ACCEPTED_FOR_REVIEW |
| 6 | P3-01 | P3 atlas coverage and sealed-TEST error maps | `figures/main/p3_atlas_coverage_and_test_errors.pdf` | Connects charts, 720 anchors, error localization, and the 16 historical joint failures. | NEEDS_VISUAL_REVISION |
| 7 | P3-02 | P3 modal comparisons for the three expert families | `figures/main/p3_three_family_mode_comparisons.pdf` | Demonstrates real routed inference for pQscaled, pq_etaaware, and pq_legacy canaries. | NEEDS_VISUAL_REVISION |
| 8 | P4-01 | P4 method success and spectral-error comparison | `figures/main/p4_method_success_and_spectral_error.pdf` | Compares the three methods over 42,000 frozen evaluations and directly matches 2,000 common TEST points to the classical reference at budget 720 and seed 2345. | AUTHOR_APPROVED |
| 9 | P4-04 | P4 frozen rescoring transitions | `figures/main/p4_rescoring_transitions.pdf` | Compares success percentages while retaining exact counts and the 834 frozen rescoring promotions. | AUTHOR_APPROVED |
| 10 | P0-05 | P0 empirical refinement-estimate distributions | `figures/supplementary/p0_refinement_ecdf.pdf` | Reports R0–R1 and R1–R2 spectral and modal differences for all 2,012 audited references, with 30 exact spectral zeros treated explicitly. | AUTHOR_APPROVED |

This was the original nine-figure proposal, not a final manuscript order. The author has since approved the corrected **P0-05** for section 3.3 in addition to **P0-01** for section 3.4; no other P0 figure is proposed for the manuscript. The main title is omitted only from the article variant. Its manuscript caption must state that 30 R0–R1 spectral differences are exactly zero in the stored data and are represented as cumulative mass at zero rather than by an artificial logarithmic floor. If the target journal imposes a lower figure limit, the first consolidation candidate is P3-04 into a multi-panel P3 methods/results figure; the scientific files should not be merged until author approval.

## Proposed supplementary figures and tables

- **P0:** P0-07 is now a technically validated supplementary candidate for literature validation, with author approval pending; P0-02, P0-03, P0-04, and P0-06 remain repository/supplement audit assets only. P0-05 and P0-01 remain the two author-selected P0 figures.
- **P1:** P1-02 independent modal errors; P1-03 physics diagnostics; P1-05 checkpoint summary; P1-06 training histories.
- **P2:** P2-02 error heatmaps; P2-03 seed bands; P2-04 modal/spectral ECDFs; P2-05 paired anchor influence.
- **P3:** P3-03 sealed-TEST summary; P3-05 expert catalogue; P3-06 error ECDFs; P3-07 16-failure table; P3-08 anchor-budget ablation.
- **P4:** P4-02 method-success table; P4-03 pointwise heatmaps; P4-05 paired direct-versus-seeded analysis; P4-06 transition table; P4-08 budget/seed diagnostics.

P2-03 is deliberately supplementary because P2-01 already shows individual branches and anchor locations. P3-06 is deliberately supplementary because P3-01 already localizes error in parameter space. P4-03, P4-05, and P4-08 expand the aggregate P4-01 comparison rather than repeating its main claim.

## Showcase-only assets

GEN-02 and SHOW-01 through SHOW-05 are reserved for repository communication. They are lightweight and visually clear, but they simplify the underlying protocols and must not be cited as substitutes for the manuscript figures or frozen tables. The planned P0-08 mode gallery has no canonical output and remains deferred.

## Deferred or unresolved assets

The catalogue has one remaining scientific blocker:

- **P4-07:** available timing fields mix GPU direct inference, GPU seed generation, CPU shooting, and partial end-to-end values; no homogeneous cost-accuracy comparison is justified.

The former P0-07 blocker is resolved: all 351 historical digitized coordinates are now imported with byte-level provenance and overlaid with the validated classical shooting contours. No digitization error bars are shown because the original publication raster/page, pixel calibration, curve-width record, and independent repeat picking were not found locally; the undocumented legacy `+/-0.01` display bars were rejected.

Thirteen catalogue paths currently have no canonical output file. Besides the remaining P4-07 blocker, these include planned geometry, mode-gallery, profile-replay, training-diagnostic, interface-continuity, near-neutral, residual, and reference-quality assets. They remain `NEEDS_REVIEW` or unavailable for visual acceptance; no substitute was fabricated.

## Visual findings

All 25 rendered PDFs are single-page, unclipped, and use English visible text. The fixed scientific color convention is respected where methods are compared: classical black, direct PINN pink, PINN-seeded shooting green, and random shooting blue.

Six available figures remain marked `NEEDS_VISUAL_REVISION` only because dense annotations or colorbar text require a proof at final journal column width: GEN-01, P0-03, P1-06, P2-02, P3-01, and P3-02. Their scientific content is not rejected. P4-01 has been corrected, integrated, and approved; journal-template sizing remains pending for every article variant.

## Scientific wording constraints

- P3 is reported as **1,984/2,000 historical joint spectral/modal successes (99.2%)**.
- P4 method totals are **17,878/18,000 direct PINN**, **17,978/18,000 PINN-seeded shooting**, and **5,363/6,000 random shooting**.
- Robust spectral success is never used as a synonym for joint spectral/modal success.
- No cross-method cost-accuracy statement is made.
- No unestablished modal-uncertainty claim is made.

## Approval boundary

`ACCEPTED_FOR_REVIEW` means only that an asset is technically suitable for author inspection. It does not mean that the author has approved the figure or its manuscript placement. Final selection, consolidation, caption writing, title removal, and journal-specific sizing require a separate human review.
