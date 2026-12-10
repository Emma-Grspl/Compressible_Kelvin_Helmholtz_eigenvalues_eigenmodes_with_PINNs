# KH REF2000 — P1 V5 multi-start numerical convergence calibration

V5 builds on V3 and V4 **without editing P1/V1/V2/V3/V4 files**. Uses the original frozen classical source from P1 and accepted L50 seed for each of four pilot coordinates. Historical numerical settings and the 1e-8 residual gate are unchanged.

Each of ten settings is solved under seven deterministic optimizer variants: finite difference steps 0.001, 0.005, 0.02 (using the original log-ci or linear-ci parameterization by branch), and ci perturbations ±0.2%, ±0.5%. The solver must return **at least two accepted roots from distinct initial ci** with |delta c|<=1e-5 and relative |delta ci|<=1% at the *same integration setting*. All attempts including failures are stored in results/task_XXX/all_optimizer_attempts.json. The selected root is the smallest-residual member of the closest compatible pair. An absolute distance <=5e-5 to the source L50 seed is used solely to avoid obviously different branches in this pilot, not as a general scientific branch certificate.

V5 re-runs all eight historical spectral checks, two extra L50/L60 checks, and reconstructs three modal resolutions. `--summarize` reports the historical comparison gates as `PASS_HISTORICAL_GATES_ROBUST_V5` or FAIL. **Neither status is a REF2000 reference certificate**. In particular, the intentional coarse integrator can return materially different ci even with very low residual; its error is only *reported*, not accepted as convergence of the production reference. Branch identity, truly independent seeds, and predefined ci-refinement thresholds remain future gates.

Sample CLI on Jean Zay:

```
python p1_robust_reaudit_v5/scripts/kh_sup_p1_robust_reaudit_v5.py --p1 "$WORK/KH_SUP_REF2000_V1/p1_calibration_v1" --output-dir "$WORK/KH_SUP_REF2000_V1/p1_robust_reaudit_v5" --preflight
```

No interactive `set -e`, no GPU allocation, no Slurm `--mem`. Freeze source checksums checked on preflight and before each task. Scientific code is unmodified.
