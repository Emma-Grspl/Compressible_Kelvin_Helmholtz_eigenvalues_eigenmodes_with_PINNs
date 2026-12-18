# Active figure definitions and interpretation limits

This note records definitions that are required to interpret the active
publication figures. It was checked against frozen result tables and the
implementations that produced them; no solver, model inference, training, or
benchmark was run.

## Representative subsonic classical mode

`subsonic_representative_classical_eigenmode` is the frozen TEST mode
`T2000_0000`, not the preliminary point `(M, alpha) = (0.5, 0.5)`. Its
coordinates and eigenvalue are

- `M = 0.926584773064`;
- `eta = 0.862322956622`;
- `alpha = 0.3243075673084951`;
- `c_i = 0.06478840401074258`.

The plotting routine reads `p`, `rho`, `u`, and `v` directly from
`subsonic/data/classical/test/SEALED_TEST_2000/0000_T2000_0000.npz`, restricts
display to `|y| <= 12`, and does not apply an additional display
normalization. The frozen historical producer that fixed the absolute pressure
gauge is not present as an active source file after migration. Therefore the
caption must say “archived solver gauge” and must not claim unit maximum,
unit norm, or `p(0)=1`.

Sources:

- `subsonic/provenance/historical_figure_tree/generation_scripts/generate_figures/generate_core_assets.py`, function `p0_classical_mode`;
- `subsonic/evaluation/uncertainty/jean_zay_final_run/CLASSICAL_CONTINUITY_V1/RESULTS/TEST_LOCAL_CONTINUITY_2000.csv`, row `T2000_0000`.

## Riccati diagnostic and “Core q error”

For the preliminary Riccati models, `gamma = kappa + i q = p_y / p`.
Consequently, `q` in “Core q error” is `Im(gamma)`, the phase-gradient
component of the logarithmic pressure derivative. It is not the physical
pressure derivative `p_y`.

The archived diagnostics use the unweighted discrete relative Euclidean norm

`||x_pred - x_ref||_2 / ||x_ref||_2`.

`e_gamma` (`gamma_rel_l2_full`) applies this norm to complex `gamma` on the
full shared physical grid. “Core q error” (`q_rel_l2_core`) applies it to
`Im(gamma)` on the mask

`|p_ref| >= 0.15 max(|p_ref|)`.

The predicted pressure is reconstructed through

`p(y) = exp(integral_0^y gamma(s) ds)`,

which fixes `p(0)=1` before an optimal complex pressure alignment is computed
for pressure-only error metrics. That pressure alignment is not applied to
`gamma`, because a nonzero constant complex pressure gauge leaves `p_y/p`
unchanged. The comparison is restricted to the overlap between the PINN grid
and the finite classical integration box; no extrapolation is used.

These Riccati diagnostics are supplementary modal diagnostics. They are not
the canonical atlas acceptance test on the physical pressure derivative.

Source: `subsonic/evaluation/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/KH_P12_BEST_MODAL_VALIDATOR_V2.py`, functions `mode_from_gamma`, `rel_l2`, `metrics`, and `evaluate`.

## Local classical continuity diagnostic

The subsonic local-continuity panel uses the frozen 2,000-coordinate TEST set.
Coordinates are `(M, eta)`, with each component independently scaled to
`[0, 1]` by the sample extrema:

- `M_min = 0.02007402584`, `M_max = 0.979697559476`;
- `eta_min = 0.020022374988`, `eta_max = 0.979359596949`.

A Euclidean six-nearest-neighbour graph is built in that normalized plane.
Duplicate undirected edges are removed, leaving 6,789 edges. Pressure profiles
are interpolated onto 4,001 points spanning their common physical domain. The
complex gauge-invariant pressure overlap is

`O_p = |integral conj(p_a) p_b dy| / sqrt(integral |p_a|^2 dy * integral |p_b|^2 dy)`.

The plotted pressure shape distance is exactly

`d_p = sqrt(max(0, 1 - O_p^2))`,

not `1 - O_p`. The spectral ordinate is `|c_i,a - c_i,b|`. These are
finite-distance checks between frozen classical modes. They do not prove global
branch continuity and do not measure jumps of the routed neural atlas.

Source: `subsonic/scripts/reproduce/hpc_originals/KH_CLASSICAL_CONTINUITY_AUDIT_V1.py`, functions `overlap` and `test_audit`; frozen status in
`subsonic/evaluation/uncertainty/jean_zay_final_run/CLASSICAL_CONTINUITY_V1/RESULTS/FINAL_CONTINUITY_STATUS.json`.

## Classical-refinement logarithmic floor

Exact zero successive differences are counted separately. When an older map
or ECDF needs a positive value for a logarithmic transform, the plotting code
uses the smallest positive IEEE-754 double (`numpy.finfo(float).tiny`). A value
near `10^-307` is therefore an artificial display floor, not a measured error
or a claim of 307-digit accuracy. The active caption must state this.

## Preliminary training and physical residual diagnostics

The single-point experiment contains five independently initialized runs at
`(M, alpha) = (0.5, 0.5)`. Each run uses a Riccati modal network with two output
components, `kappa` and `q`; the phrase “two modal experts” in the old schematic
is misleading and must not be used. The parametric P2 experiment uses two
modal experts separated at `alpha = 0.4`.

The physical-residual bars are frozen diagnostics from epoch 10,000. They are
not re-evaluations of the selected 20,000-epoch checkpoints. `pde_rmse_full` is
the archived full-domain pressure/Riccati residual RMSE, `F_pred_abs` the
matching-residual magnitude, and `p_overlap_error_core` the archived core
pressure-overlap error. No later recomputation was performed in this closeout.

## Timing populations

- Historical subsonic spectral-search timing (including the reported median
  near 287 ms) is a historical search-only population and is not the complete
  direct-inference timing used in the current independent-cost table.
- The cross-regime computational table reports mean recorded duration per
  attempted independent evaluation. Failures and the ambiguous supersonic
  coordinate remain in the timing population.
- Shooting duration excludes generation of the initialization. Component sums
  are recorded pipeline components, not guaranteed continuous end-to-end wall
  clock measurements.
- The repeated-timing supersonic modal ECDF contains 8,928 certified modes. The
  accompanying all-reconstruction table contains 8,966 attempted
  reconstructions. The ECDF is conditional on certification; the two
  populations must not be merged.
- CPU-hours and GPU-hours are reported separately. The positively attributable
  supersonic classical construction time covers only 87 of 246 training
  profiles and remains a lower bound.

