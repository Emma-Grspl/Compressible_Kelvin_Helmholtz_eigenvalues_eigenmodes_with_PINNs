# KH supersonic P1 V6 — Complex-plane initialization diagnostic

**Diagnostic only, never a REF2000 certificate.** This version tests the missing independence in `c_r` initialization identified by the V5 read-only two-component forensic report. Uses the same verified frozen P1 classical solver, read-only, via V5 helper. Creates only `p1_complex_seeds_v6/` outputs. No old source edits or overwritten results.

For the same four pilot coordinates, at each of `box_L50`, `strict_L50_refined`, and `box_L60`, test **15** deterministic initial spectral seeds: original, independent real perturbations ±0.0005/±0.002/±0.01, independent imaginary perturbations ±0.2%/±2%, and four coupled corners (±0.002, ±2%). The ODE settings for each case are preserved; every solve uses the same optimizer finite-difference step 0.02 to isolate seed effects. All 180 attempts are recorded, regardless of outcome.

A numeric-pass means `accepted`, `optimizer_success`, growth `ci>0` and `residual_norm<=1e-8`; "near V5 L50" means within a **diagnostic** radius 5e-5 of the strict V5 reference, not independent branch certification. The summary separates numerical acceptance, return to the seed's local spectral basin, and alternative converged roots, and measures the spread across successful starts.

Preflight (no numerical solves):

```
ROOT="$WORK/KH_SUP_REF2000_V1"
python "$ROOT/p1_complex_seeds_v6/scripts/kh_sup_p1_complex_seeds_v6.py" \
  --p1 "$ROOT/p1_calibration_v1" --v5 "$ROOT/p1_robust_reaudit_v5" \
  --out "$ROOT/p1_complex_seeds_v6" --preflight
```

Then submit `.slurm` array via `sbatch` under `fdb@cpu`, `cpu_p1`. Read outputs with the same script's `--summarize`. A successful summary is **not** a convergence/branch/modal certification and is **not** authorization to produce REF2000. Main next stage: broaden calibration over Mach and growth-rate bands, independently map stable branch and neutral-boundary geometry, then freeze a rigorous dual-component and modal acceptance policy.
