# Source evidence

## Final targeted search

Only two local basenames were found, both under `KH_SUBSONIC_ARTICLE_WORKING/These_PINN_KH_RT/src/`. Their hashes differ from the historical requirements:

| Module | Historical SHA256 | Local alternative SHA256 |
|---|---|---|
| `kh_subsonic_pinn.py` | `53cd8296e5de062adabbc4bbb04d8c57fb64f120b9ae14e61af99640b5dd2e50` | `25da4dfe3afd7b6fde779c980ea86327a8e0e59009e8332d70c624fc6d08cc4f` |
| `kh_subsonic_trainer.py` | `20a7b2131711fbce8f66fc7a58de79ab34b02238dbfa0fd8c9351ddc60444c5c` | `393b59824919e50428416b066e0ca501cb714232b8133671cac0980a208eff80` |

No candidate matched either historical SHA. Status: **not HISTORICAL_EXACT**.

## Authoritative evidence used

- P1 launcher SHA `f917fa3283866be6a5ba771529b4c9fcf72f051d89595bf6b4025543163fe35d`.
- P2 launcher SHA `83e44713cf23554936430a34dbf722d4735fb811dfef4e20bf6412a6da47444a`.
- Certified residual SHA `fe2de0e535fe47a4b122c23694b202f627eb3f51ed87732decf426906073b588`, loaded through a hash-checking adapter.
- Five frozen P1 configs and ten frozen P2 configs under the publication experiment snapshots.
- P2 audit consumer calls `build_fixed_mach_model_from_config` and `load_fixed_mach_state_dict_compat`.
- Divergent local model/trainer were used only as implementation evidence, never represented as historical bytes.

## Reconstructed scientific choices

| Property | Evidence and implementation |
|---|---|
| Inputs | Fixed Mach is a stored scalar; network inputs are compact coordinate `xi` and normalized `alpha`. |
| Mode outputs | P1/P2 set `mode_representation=riccati`; outputs are `kappa + i q = p_y/p`. |
| Spectral output | Separate alpha-to-`c_i` MLP; positive softplus output; convention `c = i c_i`. |
| Architecture | hidden 160, mode depth 4, CI depth 2, tanh, no Fourier features, two mode experts split at alpha 0.4. |
| Mapping | `y = L xi/(1-xi^2)`, L=3 non-trainable in frozen protocols. |
| Physics | Certified Riccati pressure residual and asymptotic boundary constraints. |
| Sampling | 512 interior points in xi [-0.3,0.3], 64 boundary points; uniform alpha because all adaptive fractions are zero. |
| Optimizer | Adam, lr 1e-3, gradient clipping 1.0. |
| P1 | M=alpha=0.5, physics-only, five seeds, 20k epochs. |
| P2 | M=0.5, alpha [0.1,0.8], four anchors, physics-only weights 0/0 or hybrid CI/gamma weights 5/1, five seeds, 20k epochs. |
| Checkpoints | Plain model `state_dict`, terminal every 500 epochs in frozen configuration. |

## Deliberately unresolved

Exact hybrid anchor target values, the historical audit callback/best-model metric implementation, state-dict key identity, and numerical inference equivalence require historical checkpoints/reference exports. The trainer raises `MissingScientificEvidence` instead of substituting invented values.
