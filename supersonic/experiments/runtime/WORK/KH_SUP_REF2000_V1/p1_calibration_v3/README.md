# Supersonic REF2000 — P1 full re-audit V3 (calibration, not reference certification)

This kit reads the frozen P1 code, configuration, known four pilot coordinates, and the already accepted `box_L50` root for each point. It does not change frozen P1 files or any historical code, subsonic data, or sealed test set.

- Re-run **all eight historical spectral configurations** from the same `box_L50` root, preserving original integration settings, residual threshold, and optimizer configuration.
- Additionally check a tighter `L50` integration and a larger `L60` domain to report sensitivity, **not to claim automatically validated tolerances**.
- Reconstruct three modal resolutions from the newly rerun `box_L50` root and calculate complex-aligned relative L2 comparisons.
- Report failures and relative imaginary-eigenvalue differences for coarse, nominal, higher-accuracy and larger-domain settings.
- Writes only to `KH_SUP_REF2000_V1/p1_calibration_v3/`. Does not overwrite existing results, nor reinterpret the V1 failures as successes.
- **Warm-start bias:** all reruns use the same strict L50 seed. This tests numerical consistency near the intended basin; it is not an independent discovery of the eigenvalue nor proof of branch identity.
- `PASS_HISTORICAL_GATES_REAUDIT` means the eight historical *warm-start* reruns and modal tolerance passed, not that a point is accepted for the final REF2000 database. Relative-`ci` stability and branch continuity require separately frozen gates.

Run preflight on Jean Zay before sbatch, using existing P1 snapshot and numerical module.
