# KH supersonic reference 2000 — certification gates

**READ-ONLY PREFLIGHT; NO COMPUTATION WAS RUN.**

## Blocker 1 — geometry
- Mach levels are a **draft**: 41 levels from M=1.000 to M=2.000, step 0.025.
- Quotas total exactly 2000; NOT 2000 certified eigenpairs.
- Alpha coordinates remain unset pending per-M neutral-boundary and branch discovery.
- Exact M=1 is the sonic boundary and needs special validation; M=2 must be checked.
- Select only physically admissible eigenpairs on the selected continued branch.
- If a layer cannot support its quota, redistribute only under a documented rule.

## Gate A — spectral on EVERY retained coordinate
- Independently rerun the 8 historical spectral settings (box: L20,L30,L40,L50;
  integration: coarse/nominal/strict; matching: y=0.5,1,1.5).
- For every rerun, require successful integration/optimization AND residual <= 1e-8.
- |c(L40)-c(L50)| <= 1e-5; |c(nominal)-c(strict)| <= 1e-5;
  max matching-location complex delta <= 1e-5.
- Do not exclude failed reruns when computing maxima or acceptance fractions.
- Record all 8 results, numerical configuration, status, and branch ID per point.
- Check c_i>0 for unstable branch, plus neutral boundary separately.
- Cross-check branch continuation in alpha and M, including eigenmode overlap.
- Historical 51-point audit FAILED; no grandfathering of 770 results.

## Gate B — modal on EVERY spectral-certified coordinate
- After ALL target spectra are certified, reconstruct phase-gauged p and gamma on
  coarse/nominal/strict spatial resolutions.
- Reuse historic modal nominal-vs-strict aligned p relative L2 <= 0.005.
- Independently check p,p' matching, the ODE residual, far-field decay,
  phase/gauge, finiteness and branch identity; freeze numeric thresholds
  for these *additional* tests before large-scale production.
- Only then form paired (M,alpha,cr,ci,mode) records.

## Gate C — data hygiene
- Read historical data only; create NEW versioned workspaces and outputs.
- Preserve sealed test and all subsonic campaigns without reads or writes.
- No PINN training until exactly 2000 distinct certified pairs and splits frozen.
- Never silently relax a failing threshold; use documented targeted repair.

## Reuse plan
- Historical rows found: 895 (spectral); subsets: {'lowM_canonical_full_branches': 125, 'base_dense_campaign': 770}.
- Reuse existing values as initial guesses, not as automatically accepted certificates.
- Start with 3 known problem coordinates: M=1.50,a=0.270; M=1.60,a=0.255; M=1.75,a=0.235.
- Calibration and repair can run locally first; production parallel per Mach on Jean Zay.
