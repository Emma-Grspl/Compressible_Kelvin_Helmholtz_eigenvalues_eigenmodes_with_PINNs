# Article figure and table plan

## Recommended main sequence (8 figures)

1. **Physical configuration and sampled supports.** Use a compact shear-layer schematic from existing source material together with V2 CF01. Objective: define the base flow, `(M, eta)` and `(M, alpha)`, and prevent conflation of sampled support with an instability domain.
2. **Classical spectral landscapes.** Reuse subsonic `p0_classical_spectral_landscape.pdf` and supersonic F01. Objective: establish `c_i`, `c_r` and `alpha c_i` on their certified sampled supports. Avoid a cross-`M=1` branch claim.
3. **Regime-specific neural atlases.** Use V2 CF02, optionally supplemented by supersonic F02 and subsonic `p3_routing.pdf`. Objective: explain domains, anchors and frozen routing.
4. **Training and inference methodology.** Use V2 CF03 and, if space permits, supersonic F08. Objective: separate direct inference, eigenvalue-seeded shooting and routing-independent random shooting.
5. **Representative complex eigenmodes.** Reuse subsonic `p3_three_family_mode_comparisons.pdf` and supersonic F04. Objective: show pressure and physical derivative reconstruction under one complex alignment.
6. **Spectral and modal accuracy.** Reuse subsonic `p3_atlas_coverage_and_test_errors.pdf` and supersonic F03/F05 in a curated composite or adjacent panels. Objective: report full distributions and routed failure structure.
7. **Method success and paired recovery.** Use V2 CF04. Objective: report exact rates, recovered/lost cases and common failures without causal language.
8. **Sensitivity and robustness.** Use V2 CF05A in the main text; move CF05B to the supplement unless random multistart is a central claim.

## Supplementary figures

- V2 CF05B random multistart with regime-specific stopping policies.
- Subsonic `p0_blumen_overlay_validation.pdf`, `p0_classical_mode_T2000_0000.pdf`, `p1_seed_sensitivity.pdf`, `p2_best_spectral_branches.pdf`, `p2_seed_bands.pdf`, `p3_modal_formulations.pdf`, and `p4_rescoring_transitions.pdf`.
- Supersonic F06 and detailed S01/S01B/S01C certification assets.
- Historical phase timeline only as documentary provenance, not as the main methodology figure.
- No timing figure until the harmonized campaign is closed.

## Tables

Main: T01 physical problems, T02 atlas geometry, T03 numerical protocols, T04 metrics, T05/T06 compact regime results, and T07 descriptive comparison if journal space permits. Supplement: S08 multistart, S09 timing evidence/gaps, S10 paired transitions, S11 chart detail, S12 expert detail.

## Provenance and limitations

Every proposed existing asset remains at its original path and is not duplicated. Supersonic F01 depicts sampled unstable FIX1 references, not a global stability boundary. The subsonic and supersonic TEST supports, parameterizations and spectral dimensions differ. Atlas realizations and multistart permutations are correlated configurations, not independent replicates.
