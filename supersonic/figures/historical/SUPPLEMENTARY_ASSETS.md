# Supplementary asset families

These are 18 evidence families, not a commitment to 18 separate figures. Closely related families may become multi-panel composites or paired tables after the main composition is approved.

## Current production map

| Identifier | Family | Status | Scope produced |
|---|---|---|---|
| S01 | 1, 13 | `PRODUCED_REQUIRES_EDITORIAL_REVIEW` | Certification distributions and three numerical/certification tables; historical, FIX1, and shooting protocols are kept distinct. |
| S01B | 1 | `PRODUCED_REQUIRES_EDITORIAL_REVIEW` | Two local roots, saved modes, 35-point continuation, and 34 adjacent modal overlaps. Evidence is explicitly local. |
| S01C | 1, 10 | `PRODUCED_REQUIRES_EDITORIAL_REVIEW` | Three already saved classical modes selected by minimum, median, and maximum sampled growth. |
| S02A | 3, 4 | `GENERATED_FROM_FROZEN_RESULTS_REQUIRES_EDITORIAL_REVIEW` | Active hyperparameters, domains, budgets, seeds, schedule status, and checkpoint identities for the 17 REFERENCE experts; CSV and LaTeX. |
| S02B | 11, 12 | `GENERATED_FROM_FROZEN_RESULTS_REQUIRES_EDITORIAL_REVIEW` | S5, S8, and joint counts/rates for all 17 experts and three atlas realizations; CSV and LaTeX. |
| S02C | 12, 17 | `GENERATED_FROM_FROZEN_RESULTS_REQUIRES_EDITORIAL_REVIEW` | Eight same-target robustness patterns by routed expert; CSV and LaTeX. |
| S02D | 14, 16, 18 | `GENERATED_FROM_FROZEN_RESULTS_REQUIRES_EDITORIAL_REVIEW` | Six shooting configurations with convergence, certification, outcomes, timings, and calls; CSV and LaTeX. |
| Remaining families | 2–18 | `PARTIALLY_NOT_STARTED` | Further figures and tables remain optional. Assets requiring neural fields remain blocked with F04. |

A global Blumen comparison was not produced: the transferred repository does not contain the raw digitized `ci_datasets.csv` and `cr_datasets.csv` required for a provenance-complete redraw. The available local comparison is retained in S01B and is not generalized to REF2000.

1. **Classical certification.** FIX1 residuals, strict modal discrepancy, grid sizes, certificate/mode hashes, and the explicit absence of a certified global neutral boundary. Sources: 03_REFERENCES/CLASSICAL_FINAL_REPORT.json, REF2000_CLASSICAL_2000.csv, point certificates. Convention: provenance flow plus distributions; no extrapolated stability curve.
2. **Local-domain geometry.** All 17 training rectangles, overlap multiplicity, and routed ownership at the 2,000 points. Sources: model registry and fixed routing. Training outlines and router regions must remain visually distinct.
3. **Architectures and loss functions.** Spectral/modal branches, gating, coordinate maps, residual and supervision equations. Sources: selected trainers/configs. Include the active-field audit for PINN_02 and label inherited no-op fields.
4. **Hyperparameters and budgets per expert.** Full 51-model registry (three atlases), seeds, widths/depths, active loss weights, anchors, checkpoint hashes, target counts. Source: model registry; landscape table.
5. **Density ablations.** Anchor-density experiments only where protocol-comparable. Sources: 05_ABLATIONS/FIX1_COMPARABLE_RESULTS.csv and article tables. Development evidence, not held-out confirmation.
6. **Geometric ablations.** Domain split/extent/overlap changes, grouped by compatible evaluation protocol. Source: ablation catalogue and configs. Do not rank incompatible campaigns together.
7. **Architectural and modal-representation ablations.** Width/depth/expert and kappa,q,logA versus direct p,p-prime variants. Include PINN_02 implementation details. Loss scales across representations are not numerically comparable.
8. **Loss-function and learning-rate ablations.** Spectral/modal/physics weight and LR interventions with frozen FIX1 outcomes. Sources: comparable tables and configs; report parent and baseline.
9. **Available training histories.** Stage-wise loss traces in 02_PIPELINES/*/*/training_history.csv. Normalize only within identical protocols; preserve schedule uncertainty and missing histories.
10. **Additional eigenmode comparisons.** Further predeclared examples after the F04 export mechanism is approved. Same gauge, grid, mask, and selection-freeze requirements as F04; no cherry-picking after visual inspection.
11. **Complete error distributions.** ECDFs/quantiles for spectral and S8 metrics across atlases and experts. Sources: direct pointwise CSVs; exact zeros separate on log axes.
12. **Per-expert and per-seed results.** S5/S8/joint numerator/denominator for 17 × 3 cells plus prediction dispersion. Unequal router counts and REFERENCE selection status stated.
13. **Solver parameters and fallbacks.** DOP853/root configuration, five fallback settings, initial-seed distributions, deterministic seed formula, and source hashes. Source: pinned runners and BENCHMARK_DESIGN_CLARIFICATION.md, not placeholder manifest fields alone.
14. **Detailed six-configuration shooting results.** Root, S5, certified S8, joint, calls, iterations, and timing for the six single-start configurations. Spectral and definitive modal reports must be used jointly.
15. **Exhaustive multi-start analysis.** Every stored seed order and budgets 1–3, early stopping, success/cost distributions. Retrospective reuse and non-independent orderings stated prominently.
16. **Diagnostic of 38 uncertified reconstructions.** Location, parent/configuration, numerical strict discrepancy, modal status and timing. “Uncertified” remains distinct from fail.
17. **Failure maps.** Direct and shooting maps using mutually exclusive categories: no root, S5-only fail, S8-only fail, both fail, uncertified, joint pass. Denominators and method/configuration explicit.
18. **Timing decomposition.** Warm direct spectral/modal components; shooting initialization/root/modal components; P50/P95/tails, calls, CPU models, inclusions/exclusions. Missing modal times after no-root are missing, not zero.

## Shared supplementary conventions

Use the main-figure typography, palette, zero-safe logarithmic rules, and integer/denominator annotations. Each asset exports plot-ready data and a source/hash manifest. No family authorizes new training, shooting, benchmarking, classical computation, or neural inference.
