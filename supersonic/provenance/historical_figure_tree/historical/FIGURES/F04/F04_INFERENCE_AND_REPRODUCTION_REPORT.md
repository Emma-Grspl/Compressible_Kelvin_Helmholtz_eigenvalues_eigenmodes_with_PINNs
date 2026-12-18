# F04 inference and reproduction report

## Scope and outcome

Status: **PASS — F04 produced; editorial approval pending**.

Only the three predeclared REFERENCE-atlas targets 667, 48, and 6 were evaluated. Their frozen routing, coordinates, candidates, checkpoints, and reference modes were checked before loading. No target was replaced after curve inspection. No training, optimizer, shooting solver, new classical calculation, or benchmark was imported or executed.

The archived eigenvalues and S8 metrics were reproduced successfully. The largest eigenvalue discrepancy relative to the archived neural predictions is `2.9802322387695312e-08`; the largest S8 metric discrepancy is `1.6820264470140955e-07`. These are below the historical reproduction tolerances of `5e-5` for the spectrum and `abs=1e-5, rel=2e-5` for S8 metrics. Mask sizes and pass/fail classifications agree exactly.

## Frozen cases and scientific justification

| Target | Role | M | alpha | Final expert / candidate | Modal representation | Checkpoint SHA-256 | Scientific selection rule |
|---:|---|---:|---:|---|---|---|---|
| 667 | typical | 1.325 | 0.244446279 | PINN_09 / D_PINN_09 | Riccati `(kappa,q,centered log-amplitude)` | `6ffb47513d4e84c3169d36ebbe921b4aca9f4f9a4997b6e54717c7420881d940` | Nearest median `p_rel_l2` among REFERENCE joint successes excluding PINN_02. |
| 48 | difficult | 1.025 | 0.05 | PINN_01 / P01_WIDTH_X1P5 | Riccati `(kappa,q,centered log-amplitude)` | `2b49eebeb87b17a85acd76d1bb929fa20457c884f9dd51164ef25d99761de88e` | Minimum `dp_overlap` among REFERENCE modal failures with S5 pass. This is intentionally adverse, not typical. |
| 6 | direct representation | 1.0 | 0.062299268 | PINN_02 / P02_DIRECT_P_SCALED | Direct `p_scaled`: `(Re p, Im p, Re p_y, Im p_y)` | `05553d45142741513e4729c474f7c0bb1433a606fcb9a7039baffa760253b3f0` | Nearest median `p_rel_l2` among PINN_02 joint successes. |

The three checkpoint hashes match `06_MANIFESTS/MODEL_REGISTRY.csv`, and the embedded checkpoint configurations equal the corresponding `resolved_config.json` objects exactly.

## Classical and neural spectral values

| Target | Classical `c_r + i c_i` | Archived neural `c_r + i c_i` | Reproduced neural `c_r + i c_i` | Maximum absolute delta |
|---:|---|---|---|---:|
| 667 | `0.3235307437241941 + 0.0252342954624454 i` | `0.32263779640197754 + 0.025204716250300407 i` | `0.32263779640197754 + 0.02520471066236496 i` | `5.587935447692871e-09` |
| 48 | `5.961369383845518e-12 + 0.013539324877748294 i` | `-0.002435624599456787 + 0.013693290762603283 i` | `-0.002435654401779175 + 0.013693290762603283 i` | `2.9802322387695312e-08` |
| 6 | `-7.443084695916225e-12 + 0.004069999192113199 i` | `0.0024994611740112305 + 0.00762593699619174 i` | `0.0024994313716888428 + 0.0076259407214820385 i` | `2.9802322387695312e-08` |

## S8 reproduction

| Target | Archived / reproduced `p_rel_l2` | Archived / reproduced `p_overlap` | Archived / reproduced `dp_overlap` | Mask | Modal pass |
|---:|---|---|---|---:|---:|
| 667 | `0.011001210328628505 / 0.011001221130669342` | `0.999939484854611 / 0.9999394847357683` | `0.999899109575044 / 0.9998991090410707` | `241 / 241` | `1 / 1` |
| 48 | `0.026556433062601557 / 0.02655646242569617` | `0.9996473157384016 / 0.9996473149583469` | `0.6521127183074067 / 0.6521128865100514` | `241 / 241` | `0 / 0` |
| 6 | `0.012930081258382973 / 0.012930081708504253` | `0.999916382386818 / 0.9999164848545758` | `0.9684889024558753 / 0.9684889213005211` | `241 / 241` | `1 / 1` |

The difficult case fails only the frozen derivative-overlap threshold (`dp_overlap < 0.8`) while retaining close pressure agreement. This behavior is shown, not corrected or smoothed.

## Exact transformations and alignment

The adapter loads the archived model classes and checkpoint-embedded configuration. Inputs are passed through the model's native normalization and modal encoder. The physical grid is exactly `linspace(-12,12,241)`, and the historical inverse compactification is

`xi = 2 y / (s + sqrt(s^2 + 4 y^2))`, with `s = 3`.

For Riccati models, the archived reconstruction is reproduced: phase is the centered cumulative trapezoidal integral of `q`, pressure is `exp(clip(log_amp,-70,70) + i phase)`, and `p_y = p (kappa + i q)`. For PINN_02, the `p_scaled` forward method returns pressure and the physical derivative after multiplying the raw derivative channels by `alpha`; no Riccati fields are manufactured.

Reference pressure and Riccati fields are linearly interpolated from the SHA-pinned strict classical mode onto the common grid, and reference derivative is `p_ref (kappa_ref + i q_ref)`. The S8 mask is `abs(p_ref_grid) >= 0.02 max(abs(p_full_reference))` and contains all 241 grid points in each displayed case.

A single complex factor

`a = vdot(p_pred_unaligned[mask], p_ref[mask]) / vdot(p_pred_unaligned[mask], p_pred_unaligned[mask])`

is determined from pressure and applied unchanged to both `p_pred_unaligned` and `p_y_pred_unaligned`. The resulting factors are:

- target 667: `0.9970306369826121 - 0.009201939894835842 i`;
- target 48: `0.9997587612489368 + 0.0034369004368257675 i`;
- target 6: `1.0004583195913554 - 0.0030808569391054634 i`.

## Software environment

- Host: `macOS-26.6.2-arm64-arm-64bit`.
- Python: `3.10.20`, executable `/opt/anaconda3/envs/project1/bin/python`.
- PyTorch: `2.10.0`; NumPy: `2.2.6`; Matplotlib: `3.10.8`.
- Device: CPU; `torch.inference_mode()` / gradients disabled.
- No dependency was installed. An existing Conda environment was used. The environment also contains SciPy and Pillow; pandas was not required.

The numerical differences above are consistent with float32 model evaluation and the local PyTorch runtime. They do not change any threshold classification.

## Implementation and source files

- Inference-only adapter: `09_ARTICLE_ASSETS/GENERATION_SCRIPTS/export_f04_neural_fields.py`.
- Dual-version generator: `09_ARTICLE_ASSETS/GENERATION_SCRIPTS/generate_f04_complex_eigenmodes.py`.
- Riccati model: `02_PIPELINES/SHARED_DEPENDENCIES/objects/3ebb0362c92853c0d7bafcb3bab7a7b2c00c4a471d45765a0d289e1f675556f7/kh_supersonic_global_kappa_q_logamp.py`.
- Direct model: `02_PIPELINES/SHARED_DEPENDENCIES/objects/f98d134c0f81494ddd7ecef06f13cc2047221dbe9157183d60373943f9ad0049/kh_direct_model_v1.py`.
- Mapping: `02_PIPELINES/SHARED_DEPENDENCIES/objects/0f4c059143191083f13b7cadf4279c609ed8d0a3ddd4d032f7eaf4a2bd8ed2e5/kh_supersonic_riccati_residual.py`.
- Historical scorers: object hashes `9307c878...` (Riccati) and `e5bafa53...` (direct).
- Frozen routing: `03_REFERENCES/FIXED_ROUTING_2000.csv`.
- Archived scalar results: `04_RESULTS/REFERENCE/POINTWISE_FIX1_2000.csv`.

Every relative source path and SHA-256 used by the adapter is recorded in `data/F04_REPRODUCTION_CHECKS.json`; the complete output/source manifest is `F04_MANIFEST.json`.

## Figure design and validation

The figure uses three rows (typical, difficult, direct representation) and two columns (pressure, physical derivative). Black solid/dotted curves denote classical real/imaginary parts; Direct PINN magenta dashed/dash-dotted curves denote neural real/imaginary parts. Pressure limits are shared across cases. Derivative limits are linear and adapted per case so that the difficult archived derivative mismatch remains visible; the exact scale is given by the axes.

The repository version includes the general title. The publication version removes it, reclaims the vertical space, and displays no internal target identifier. Both versions use the same 723-row plotted-data CSV and preserve identical curves, axes, metrics, and legend.

Automatic checks confirm PDF/SVG/PNG existence and hashes, 320 dpi PNG dimensions, vector-only PDFs, SVG text and panel labels, source hashes, common intermediate data, and reproduction status. Both PDFs were rendered with Poppler and inspected. DejaVu Sans and DejaVu Sans Bold Type0 descendant font streams are embedded in both PDFs.

## Output bundle

- Repository: `repository/F04_REPOSITORY.pdf`, `.svg`, `.png`.
- Publication: `publication/F04_PUBLICATION.pdf`, `.svg`, `.png`.
- Preview: `preview/F04_dual_version_preview.png`, `.svg`.
- Plot data: `data/F04_PLOTTED_DATA.csv` plus one CSV/NPZ/JSON field bundle per target.
- Reproduction: `data/F04_REPRODUCTION_CHECKS.json`, `data/F04_ENVIRONMENT.json`.
- Documentation: `F04_CAPTION.md`, `F04_MANIFEST.json`, `F04_VALIDATION.json`, `F04_VISUAL_QA.md`.

## Interpretation limits

These are three fixed examples from the development-selected REFERENCE atlas. They do not establish global branch accuracy, global stability boundaries, or independent generalization. Target 48 is intentionally the worst archived derivative-overlap modal failure within its predeclared selection class and must not be presented as typical. PINN_02 is a direct-pressure architecture and must not be described as predicting `kappa`, `q`, or `log_amp`.
