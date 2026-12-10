# Supersonic KH REF2000 — P1 targeted numerical repair V2

V2 is a *diagnostic*, not a new certificate. The V1 frozen code, V1 convergence results, archived subsonic datasets and production classical data are all read-only.

Input: accepted strict (`box_L50`) roots and rejected run IDs from V1 `spectral_runs.csv` for the three difficult points.

For each rejected setting, V2:
  1. Evaluates the independent Riccati matching residual at the accepted strict root.
  2. Re-solves the same classical Riccati problem using the accepted strict root as seed and the historical finite-difference parameter (`linear_ci_diff_step=0.001`).
  3. Re-solves using a diagnostic `linear_ci_diff_step=0.02`, while keeping the physical equation, spatial integration settings, and acceptance threshold unmodified.
  4. Records all attempts, even failures, plus complex/relative-ci deviations against the strict root.

V2 does NOT retroactively change V1 FAIL to PASS. After this diagnostic we need an independent full eight-setting requalification, modal tests, extra near-neutral robustness checks and branch-verification before accepting any reference.
