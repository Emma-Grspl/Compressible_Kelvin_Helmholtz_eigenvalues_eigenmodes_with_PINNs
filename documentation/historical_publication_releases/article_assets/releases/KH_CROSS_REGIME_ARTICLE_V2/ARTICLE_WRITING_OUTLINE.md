# Article writing outline

No complete manuscript source was found in the integrated repository; the available `supersonic/reports/publication_release/MANUSCRIPT_UPDATE_GUIDE.md` was inspected read-only. This outline therefore maps verified assets and audits without editing manuscript files.

## 1. Introduction

Objective: motivate compressible Kelvin-Helmholtz spectral prediction and reliable neural/classical hybridization across two regimes. State contributions: regime-specific expert atlases, frozen autonomous routing, reference-free numerical certification, common scientific scoring, and paired recovery analysis. Avoid claiming one continuous branch through `M=1`.

## 2. Compressible shear-layer spectral problem

Define the base flow, normal modes, complex phase speed and growth rate. Separate subsonic `c_r=0` from the selected supersonic `(c_r,c_i)` branch. Present pressure/Riccati formulation, far-field choices and reconstruction of `p_y`. Use T01 and CF01. Source the already completed physical-model audits; explicitly distinguish sampled evaluation support from the physical instability domain.

## 3. Classical solvers and certification

Describe normalized complex matching residual, DOP853, TRF, fallback starts, root residual, fixed-root modal reconstruction, 241-point mask and single complex alignment. Use T03-T04. Explain legitimate differences in spectral dimension, bounds and strict/non-strict wrappers. Missing information: a single manuscript-ready derivation reconciling all notation should be prepared from the audits, not inferred from plots.

## 4. Neural expert atlases

Describe subsonic 50-chart geometry, 720 unique anchors and 864 allocations; describe supersonic 17-expert geometry, 246 unique coordinates and 358 allocations. Explain frozen routing and three configuration/realization sets. Use CF02 and T02. Do not frame expert counts as a controlled capacity comparison.

## 5. Direct and hybrid inference protocols

Use CF03. Direct PINN returns spectral/modal predictions after frozen routing. PINN-seeded shooting transfers the eigenvalue only. Random shooting is independent of router/PINN input. Numerical certification precedes TEST scoring. Define all headline denominators before reporting results.

## 6. Spectral and modal results

Use the classical landscape and eigenmode figures proposed in the plan, plus T05-T06. Report full-distribution accuracy before representative cases. State that difficult examples are selected by frozen rules. Avoid extending FIX1 interpolations into unsampled regions.

## 7. Reliability, paired recovery and sensitivity

Use CF04, CF05A and S10. Report subsonic transitions `17,878/0/113/9` and nearest-anchor supersonic transitions `5,548/54/299/99`; retain historical FIX1 `5,582/77/272/69` separately. Use descriptive language because configurations are correlated. Present CF05B/S08 as a policy analysis with explicit stopping-rule differences.

## 8. Computational cost

Current status `NOT_CLOSED`. Describe only within-scope archived timing evidence and the missing harmonized measurements in S09. Do not report a cross-regime speedup or definitive timing figure. Replace this section after the separately authorized common campaign.

## 9. Discussion and limitations

Discuss physical differences actually established, support limitations, branch-selection scope, development selection of REFERENCE, correlated configurations, and numerical-versus-scientific certification. State that high sampled-support success does not certify a global stability boundary or all physical branches.

## 10. Reproducibility

Point to the frozen registries, source SHA-256 manifest, scripts, captions, table bundles and V2 checksum file. State that this editorial release ran no model, solver, shooting, optimization, training or benchmark.
