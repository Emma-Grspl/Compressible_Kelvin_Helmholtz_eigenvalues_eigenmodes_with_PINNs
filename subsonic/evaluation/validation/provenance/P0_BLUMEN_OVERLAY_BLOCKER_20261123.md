# P0 Blumen overlay validation — source audit and blocker

> Historical status (2026-11-23). The missing-source blocker was resolved on
> 2026-11-24 by the provenance-controlled import documented in
> `validation/provenance/P0_BLUMEN_OVERLAY_VALIDATION_20261124.md`. The absence
> of defensible digitization-error calibration remains unresolved, so the final
> overlay intentionally has no error bars.

Status: **BLOCKED — NO FIGURE GENERATED**

## Repository audit

The repository does not contain an integrated Blumen digitization dataset. The paths expected by the retained historical scripts are absent:

- `src/KH_RT_Blumen/subsonic/`
- `assets/blumen_shooting/`
- `assets/blumen_shooting_hybrid/`
- `assets/blumen_shooting_robust/`

This agrees with the existing repository records: P0-07 is `BLOCKED` in `assets/full/ASSET_CATALOG.csv` and `manuscript/FIGURE_SELECTION.csv`, while `reproducibility/REPRODUCIBILITY_MATRIX.csv` records `BLOCKED_NO_DIGITIZED_SOURCE_DATA`.

## Historical local files found outside the repository

A read-only audit found five digitized subsonic CSV files in the separate historical workspace:

`/Users/emma.grospellier/Thèse/These_PINN_KH_RT/KH_RT_Blumen/subsonic/`

| File | Rows | SHA256 |
|---|---:|---|
| `0.00.csv` | 74 | `375c86253ed67a88c529ee68bb36eb179572bd934a0422689d3a359dc7e2bc6d` |
| `0.05.csv` | 104 | `7f60bb3df9a4884998518b4e03007ad95c4c0e05ee0c85416d4190154e5a93c3` |
| `0.10.csv` | 97 | `83982acb9e59f3401cb25ec0f97a66f0557eaa3098ef83c62246d6f31e5fd074` |
| `0.15.csv` | 48 | `beb4502934d9722266f48bf1f01a8867e9b78cf65f47facb79337c2cfe8ebf68` |
| `0.175.csv` | 28 | `f871c762c5a9b2681c9247f100e42a45db945feedeebfcd8f4aa5f06361da6f7` |

The 351 rows have exactly two semicolon-separated, decimal-comma fields interpreted by the historical scripts as `(Mach, alpha)`. The filename is interpreted as the constant `omega_i` isoline level. There is no header, point identifier, uncertainty column, error-bar column, digitization-method metadata, or local document defining how an uncertainty should be reconstructed.

These files are outside `KH_ARTICLE_SUBSONIC`, are absent from its provenance and integrity manifests, and have not been integrated or approved as scientific inputs. They were therefore not copied or used.

## Classical data found

The repository contains frozen classical references, including:

- `results/p0/classical_reference_snapshot/results/subsonic_classical_robust_reference_points.csv`;
- `results/uncertainty/jean_zay_final_run/CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_ALL_2012.csv`;
- 720 classical TRAIN profiles and 2,000 classical TEST profiles.

These provide `Mach`, `alpha`, and classical spectral quantities such as `ci`; `omega_i` is represented in historical shooting exports as `alpha * ci`. They are not a frozen point-for-point evaluation on the 351 external Blumen coordinates, so a direct overlay would require either an approved matched export or a new shooting evaluation/interpolation protocol.

Historical outputs also exist outside the repository under `archive/old_assets/assets_snapshot_2026-04-08/blumen_shooting/`. They include a 225-row shooting grid and pointwise `abs_omega_residual`/distance diagnostics. Those residuals measure disagreement between the solver and a digitized isoline; they are not documented digitization uncertainties and cannot be used as Blumen error bars.

## Scientifically coherent comparison, if the blocker is resolved

The retained scripts define the intended comparison as constant-`omega_i` isolines in the `(Mach, alpha)` plane: digitized Blumen points at levels `0`, `0.05`, `0.10`, `0.15`, and `0.175` overlaid with classical shooting contours at the same levels. A valid publication figure would additionally require an approved, documented uncertainty for the digitized coordinates or isoline location.

## Blocking conditions

The requested figure cannot be generated because:

1. no digitized Blumen source is integrated and provenance-validated inside the repository or its integrated data directories;
2. no Blumen error bars or approved reconstruction method for them are present locally;
3. the available historical solver residuals are not legitimate substitutes for digitization error bars;
4. no frozen classical export is matched to all 351 Blumen coordinates under a documented protocol.

No scientific file, catalogue, selection index, export manifest, script, or figure was modified. No solver, interpolation campaign, training, or web lookup was run.
