# Final article assets report

## Outcome

The shared numerical core, common scientific scoring and canonical-release choices are closed sufficiently for manuscript drafting. Scientific results are frozen at 17,878/18,000, 17,991/18,000 and 4,580/6,000 for the three subsonic methods; and 5,602/6,000, 5,847/6,000 and 3,079/6,000 for nearest-anchor supersonic methods. Historical FIX1 values 5,659/6,000 and 5,854/6,000 remain historical-only.

## Canonical releases selected

- Subsonic: `KH_SUB_P4_HARMONIZED_20261212_V1`, with C50/N720 retained as the canonical atlas and N680/N800 treated as anchor-budget sensitivity.
- Subsonic sequential multistart: `P4_RANDOM_MULTISTART_NUMERIC_STOP_V2`, a reference-free stopping recomposition of archived attempts.
- Supersonic: `NEAREST_ANCHOR_RELEASE_V1` for direct inference and `NEAREST_ANCHOR_V1/MODAL_RESULTS_FIX1_V1` for shooting.
- Supersonic historical FIX1 routing is retained for provenance only and excluded from canonical headline aggregation.

## Reservations lifted and legitimate differences

The restored C1 sources make the executed residual, optimizer, fallbacks and fixed-root reconstruction inspectable. The prior provenance audit also verifies all 450 subsonic checkpoint/configuration pairs. The 10,257 support-limited cases and the autonomous nearest-anchor decisions are now explained without altering a scientific result.

Legitimate regime differences remain: one versus two spectral variables, `c_r=0` versus a selected `c_r>=0` branch, `c_i` upper bounds 1 versus 0.20, different parameter coordinates, atlas geometries and TEST populations. These are documented adaptations, not hidden protocol mismatches.

## Methodological closure

The ODE, complex residual, DOP853 integrator, TRF family, fallback policy and root threshold are common. Spectral dimension, bounds and several modal wrapper inequalities are regime-specific and scientifically legitimate. The common-mask audit verifies classification stability while recording the residual common-grid/native-grid maximum distinction. The 10,257 initially unscorable cases were reference-support cases, not shooting failures.

## Assets and disposition

The inventory contains 704 existing files: 254 article-facing canonical, 281 historical-only and 169 supporting/repository files. Existing sources were neither corrected nor overwritten. Six new multipanel figures (18 exports), seven main table bundles and five supplementary table bundles were generated. Supersonic F01–F08/S01/S01B/S01C remain consistent with the prior PASS audit. Full error-distribution and homogeneous cost figures were not fabricated from incompatible or absent populations.

| Disposition | Count | Interpretation |
|---|---:|---|
| Existing files inventoried | 704 | Figures, tables, scripts, captions, data and manifests |
| Existing article-facing files reused by reference | 254 | No byte duplication or modification |
| Existing assets corrected in place | 0 | Historical and canonical sources were preserved |
| New scientific figure assets | 6 | 18 PDF/SVG/PNG exports |
| New table bundles | 12 | CSV, Markdown and LaTeX |
| New assets validated | 17 | Five complete figures and twelve tables |
| Existing historical-only files | 281 | Excluded from canonical main-result substitution |
| Partial assets | 1 | SF01 timing scopes |
| Pending assets | 1 | Homogeneous full timing comparison after a future campaign |
| Not reproducible from archived data alone | 1 | Fully harmonized pointwise error-distribution comparison |

No existing asset was corrected in place. Supersonic F01–F08, S01, S01B and S01C are reused under their prior PASS audit; subsonic article assets are referenced under their original P1–P4 identity. Historical-routing FIX1 summaries and legacy native-grid/timing interpretations are excluded from canonical main-result substitution but remain available in the inventory.

## Allowed comparisons

Within-regime method rates, paired direct-to-hybrid transitions, budget/seed sensitivity, expert routing strata and sequential multistart policies are publishable with their exact denominators. Cross-regime method rates are descriptive only.

## Comparisons not authorized

No continuous branch through `M=1`, complete certifier identity, causal cross-regime effect, independent replicate inference, pristine FIX1 development holdout or end-to-end timing speedup is supported.

## Timing status

Supersonic direct/shooting timing is valid within its archived scope. Subsonic direct timing uses four Torch threads and a variable native grid; subsonic shooting modal durations are absent. The minimal one-thread, 241-grid campaign is specified but was not run. SF01 is intentionally partial; a future timing update must create a new release.

## Independent verdicts

### Scientific results readiness — READY WITH DOCUMENTED LIMITATIONS

The frozen results, provenance, tables, captions and non-timing figures are ready for manuscript drafting.

### Computational benchmark readiness — NOT CLOSED

The missing subsonic modal durations and unequal direct scopes require the planned complementary timing campaign before a homogeneous computational comparison.
