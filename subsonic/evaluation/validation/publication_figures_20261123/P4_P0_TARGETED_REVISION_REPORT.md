# Historical targeted P4 and P0 revision report

> Superseded as a current-path reference by `CANONICAL_INTEGRATION_REPORT.md`. The revision paths below document the pre-integration review stage only; the approved figures now live at their canonical repository paths.

## Overall status

`PASS` for source integrity, cardinalities, explicit matching, export integrity, and visual inspection. The three outputs are revision candidates; the existing canonical figures were not deleted or overwritten. Author approval and the journal template remain pending.

## P4 method comparison

The revised four-panel figure adds the classical reference directly without treating it as a fourth method:

- final joint-success percentages remain based on the frozen 21 configurations;
- predicted versus classical `c_i` uses exactly 2,000 common TEST identifiers;
- the matched protocol is budget 720 and seed 2345 for PINN direct and PINN-seeded shooting, and seed 2345 for random shooting (anchor budget not applicable);
- `ci_ref_frozen` agrees exactly across the three selected method exports;
- the maximum disagreement between stored `ci_error_nominal` and recomputed `abs(ci_pred-ci_ref_frozen)` is `3.33e-16`;
- the black line is the classical equality relation `y=x`, not a success method;
- the error CDF is labelled explicitly as `|Δc_i|=|c_i(method)-c_i(classical)|`; no artificial classical ECDF at zero is plotted;
- the budget/seed panel keeps each frozen seed visible and does not pool different budgets into the matched spectral comparison.

No fixed-Mach or fixed-eta parametric cut was available in the P4 pointwise export: the 2,000 irregular sealed TEST points do not form a common one-dimensional slice. The prediction-versus-reference plot is therefore the explicit, lossless alternative.

## P4 rescoring

The revised rescoring figure uses percentages as the primary axis and retains exact counts:

- PINN direct: 17,878 initial, 0 promoted, 17,878 / 18,000 final (99.3%);
- PINN-seeded shooting: 17,349 initial, 629 promoted, 17,978 / 18,000 final (99.9%);
- random shooting: 5,158 initial, 205 promoted, 5,363 / 6,000 final (89.4%);
- total promotions: 834.

Promotions use hatching and a lighter shade of the method color. No timing curve or invented classical runtime was added.

## P0 refinement audit and correction

The original `p0_refinement_ecdf` computes `-log10(max(error, finfo(float).tiny))`. Thirty spectral rows are exactly zero in both R0–R1 and R1–R2; replacing those zeros with the smallest positive normal floating value produces the misleading approximately 307-decimal-digit tail. The original refinement map uses the same floor for `LogNorm`, which explains its approximately `1e-307` color scale.

The frozen table contains 2,012 rows: 2,000 TEST, one P1, and eleven P2. The revised figure plots the pairwise differences directly:

- spectral: `abs(c_i(R0)-c_i(R1))` and `abs(c_i(R1)-c_i(R2))`;
- pressure and transverse velocity: the archived pairwise relative L2 differences;
- exact spectral zeros remain a 30/2,012 CDF mass at zero and are explicitly annotated instead of being placed on the logarithmic axis.

The stored R0–R1 spectral differences reproduce from `ci_R0` and `ci_R1` to within `2.22e-16`; the archived reference estimate exactly equals `max(R0-R1,R0-R2)` at stored precision. R1–R2 is smaller than R0–R1 for 96.87% of spectral rows and 100% of pressure and velocity rows. These data support an empirical refinement-sensitivity statement, not a formal convergence order: the archive defines tolerance levels, not a grid-spacing ratio or asymptotic order model.

## Files and validation

- Generator: `scripts/generate_figures/generate_targeted_revisions.py`.
- Scientific audit: `figures/revisions_20261123/audit/TARGETED_REVISION_SCIENTIFIC_AUDIT.json`.
- Export manifest: `figures/revisions_20261123/audit/TARGETED_REVISION_FIGURE_MANIFEST.csv`.
- Validation summary: `validation/publication_figures_20261123/VALIDATION_SUMMARY.json`.
- All four frozen inputs have identical SHA256 before and after generation.
- 9/9 revision exports and 27/27 article exports pass SHA256 verification.
- No 42,000-evaluation campaign, solver run, training run, checkpoint write, or scientific-result modification was performed.

## Pending decisions

1. Author approval of the revised P4 four-panel layout.
2. Author approval of the percentage-based P4 rescoring layout.
3. Author approval of the corrected P0 refinement ECDF for section 3.3.
4. Journal dimensions before any claim of formal one-column/two-column compliance.
