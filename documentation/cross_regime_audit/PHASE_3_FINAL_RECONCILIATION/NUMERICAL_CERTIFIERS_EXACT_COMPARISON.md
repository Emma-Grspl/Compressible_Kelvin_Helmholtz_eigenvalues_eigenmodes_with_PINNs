# Exact comparison of the numerical certifiers

## Verdict

The releases share the Riccati/DOP853 core, the normalized complex matching residual, TRF with a central three-point Jacobian, five fallbacks, first-certified stopping, a freshly evaluated residual threshold of `1e-8`, and fixed-root nominal/strict reconstruction. They are not complete logical copies: the subsonic branch fixes `c_r=0`, optimizes one variable, allows `c_i<=1`, and bundles fixed-root spectral checks; the supersonic branch optimizes `(c_r,c_i)`, selects `c_r>=0`, and uses `c_i<=0.20`. The modal wrappers also use non-strict inequalities in C1 and strict inequalities in the supersonic runtime.

## Verified sources and functions

- `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/code/kh_sub_shooting_1d.py`, `solve_one`, SHA `d4e51272fa5eb70e4cd828c2b959e72c7f687435a3978474174ebed03bc1bad0`.
- `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/code/kh_sub_modal_fixedroot_v1_1.py`, `reconstruct_one`, SHA `b7345620b58ed9a14c3bf07a7238897e5bf6afaf06539b4f804638bbc48e2118`.
- `supersonic/benchmarks/shooting/PIPELINE/p1_riccati_physical_v1.py`, SHA `655695d1fe44b2fd6094292cc587371674a7fc9029751d94943135d93fcad8cf`.
- `supersonic/.../S4AB_ABLATION_N130_JOINT_REF2000_V1_20261113/code/s4ab_joint_ref2000_v2.py`, `classical_mode`, SHA `d725ae...`, pinned by `MODAL_PLAN.json`.

Archived supersonic discrepancies are below `1.32e-5` against the `1e-3` limit and archived root residuals are below `9.83e-9`; there is no observed equality-boundary case. Complete raw C1 far-field magnitudes were not persisted, so full casewise literal equivalence is not established. `c_r>=0` is an archived numerical branch-selection rule, not a universal admissibility theorem. The eight C1 checks certify a numerical reconstruction; they are not S8, which is reference-based scientific scoring.
