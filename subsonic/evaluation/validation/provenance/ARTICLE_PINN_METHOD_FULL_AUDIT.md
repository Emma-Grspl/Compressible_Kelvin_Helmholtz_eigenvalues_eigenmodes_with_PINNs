# Scientific audit for the “Physics-informed spectral atlas” methods section

Date of audit: 2026-11-24  
Repository: `KH_ARTICLE_SUBSONIC`  
Scope: read-only audit of scientific sources; no training, shooting, reference generation, checkpoint change, or figure change was performed.

## 1. Verification status and evidence policy

The evidence hierarchy used here is: executed release code and signed receipts/checkpoint manifests; active release configuration; frozen campaign reports; reconstructed sources; descriptive documentation. An older campaign never overrides the final release.

| Protocol | Status | Publication status |
|---|---|---|
| P1, fixed point | `CONFIRMED` for the frozen configuration, outputs, and portable checkpoint behaviour; `NOT VERIFIED` for byte-identical historical model/trainer source | Usable with the source-reconstruction caveat and checkpoint-selection conflict below |
| P2, fixed-Mach sweep | `CONFIRMED` for the frozen paired configuration, outputs, anchors, and portable checkpoint behaviour; `NOT VERIFIED` for byte-identical historical model/trainer source | Usable with the source-reconstruction caveat and checkpoint-selection conflict below |
| P3, subsonic atlas | `CONFIRMED` | Canonical source is `C50_N720_BASELINE_FULL_MODAL_RELEASE_v1`; do not describe C49/N340 as final |
| P3, supersonic atlas | `NOT VERIFIED` | No definitive local release, checkpoint registry, configuration, or certification package was found |
| P4, inference and shooting | `CONFIRMED` for the three final algorithms and frozen subsonic benchmark protocol; some hardware details remain `NOT VERIFIED` | Usable if timing scopes and the post-hoc rescoring status are stated exactly |

Status meanings:

- `CONFIRMED`: directly supported by the canonical local code/configuration/receipt.
- `NOT VERIFIED`: indispensable evidence is absent locally.
- `HISTORICAL ONLY`: true for an earlier campaign but not a description of the final release.
- `CONFLICT`: two local sources make incompatible claims; both are recorded below.

## 2. Canonical sources

### P1 and P2

- P1 frozen launcher: `results/p1/fixed_M_alpha_snapshot/frozen_campaign/run_p1_single_point_physics_only_20k.py`.
- P1 frozen report: `results/p1/fixed_M_alpha_snapshot/frozen_campaign/P1_FROZEN_RESULTS_2026-09-24.md`.
- P2 frozen launcher: `results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/run_p2_fixed_mach_alpha_sweep.py`.
- P2 frozen report: `results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/P2_FROZEN_RESULTS_2026-09-25.md`.
- P2 audit metadata: `results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_AUDIT_METADATA.json`.
- Certified retained residual: `src/pinn/p1_p2_partial_snapshot/src/physics/kh_subsonic_residual.py`.
- Source gap record: `src/pinn/reconstruction/P12_PINN_TRAINER_V1/SOURCE_EVIDENCE.md`.
- Portable load and canary evidence: `validation/local_inference_20261122/`.

The historical model and trainer hashes recorded in `SOURCE_EVIDENCE.md` are not present byte-for-byte. The files under `src/pinn/reconstruction/P12_PINN_TRAINER_V1/` are useful reconstructions, not proof of the exact historical implementation. Claims based only on them are marked accordingly.

### P3 subsonic

Canonical release root:

`results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/`

The decisive files are `configs/global/training.json`, `configs/global/modal_supervision.json`, `scripts/train_stage.py`, `source/runtime/*.py`, `MODAL_TRAINING_CHANGELOG.md`, the 50 expert configurations, the stage receipts, and the production `ATLAS.json`. The older C49/N340 protocol is `HISTORICAL ONLY`.

### P4

Canonical snapshot root:

`results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/`

The decisive files are the final methodology record, direct-inference benchmark, PINN-seeded shooting implementation, random-seeded shooting implementation, and V2 modal-coverage rescoring package.

## 3. Preliminary PINN formulations: P1 and P2

### 3.1 Common physical formulation

Both protocols concern the subsonic temporal problem with the base velocity

\[
U(y)=\tanh y, \qquad c=i c_i,
\]

and use the complex Riccati variable

\[
\gamma=\frac{p_y}{p}=\kappa+i q_R.
\]

Here `q_R` denotes the imaginary component of the Riccati variable; it must not be confused with the P3 physical derivative `q=dp/dy`. With the compact coordinate

\[
y=\frac{L\xi}{1-\xi^2+10^{-8}}, \qquad L=3,
\]

the retained residual is

\[
\mathcal R_\gamma =
\gamma_y-
\left[-\gamma^2+
\frac{2U_y}{U-c}\gamma+
\alpha^2\{1-M^2(U-c)^2\}\right].
\]

The implementation differentiates the two real outputs by automatic differentiation and applies asymptotic Riccati boundary targets. It also constrains the centre and a near-boundary band. The retained configuration does not enforce modal symmetry and contains no shooting loss.

### 3.2 P1: single-point physics-only formulation

| Item | Executed protocol |
|---|---|
| Physical point | `M=0.5`, `alpha=0.5` |
| Inputs | modal branch: compact position and normalized `alpha`; spectral branch: `alpha` |
| Outputs | modal: `(kappa, q_R)`; spectral: positive `ci` |
| Architecture | two modal experts, each 4 hidden layers of width 160; spectral MLP with 2 hidden layers of width 80; `tanh`; no Fourier features |
| Routing | split at `alpha=0.4`; the fixed P1 point uses the upper-alpha expert |
| Classical supervision | none in the objective; classical modes are audit-only |
| Physics sampling | 512 interior and 64 boundary samples per epoch; central mapped window |
| Active weights | PDE 1; asymptotic boundary `kappa` 10 and `q_R` 20; centre `kappa` 5; centre-peak 2; boundary-band `kappa` 2 and `q_R` 8; `ci` smoothness 0.5 |
| Optimisation | joint spectral/modal optimisation from epoch 1; Adam, learning rate `1e-3`; gradient norm 1 |
| Budget | 20,000 epochs |
| Seeds | five: 1234, 2345, 3456, 4567, 5678 |
| Evaluation | independent classical spectral/modal audit, not a training target |

The launcher is direct evidence for the configuration. Exact historical trainer reductions are `NOT VERIFIED` because the byte-identical trainer source is missing.

### 3.3 P2: fixed-Mach sweep

| Item | Executed protocol |
|---|---|
| Domain | `M=0.5`, `alpha in [0.1,0.8]` |
| Variants | physics-only and hybrid, paired by seed |
| Classical anchor positions | `alpha={0.1, 0.287, 0.52, 0.8}` |
| Physics-only supervision | spectral and Riccati-anchor weights both zero |
| Hybrid supervision | `w_ci=5`, `w_gamma=1`; direct complex `gamma` supervision on 97 `xi` positions at each of the four anchors, every epoch |
| Other settings | identical between paired variants, apart from the two supervision weights and output path |
| Architecture and physics | same retained Riccati architecture and physics constraints as P1 |
| Optimisation | spectral and modal branches jointly optimised from epoch 1; no staged freeze; Adam, `1e-3`; gradient norm 1 |
| Budget | 20,000 epochs |
| Seeds | five paired seeds |
| Evaluation | independent classical sweep and modal audits |

P2 differs from P1 in three methodological ways: it is parametric in `alpha`; it removes the P1 spectral smoothness term; and its hybrid variant supplies both spectral `ci` and complex Riccati modal labels at four fixed classical anchors.

### 3.4 P1/P2 checkpoint conflict

The frozen P1/P2 reports identify the epoch-20,000 checkpoints as the primary fixed-budget outputs. `models/MODEL_REGISTRY.csv`, however, registers 15 `model_best.pt` files as `FROZEN_BEST_NON_TERMINAL`. This is a `CONFLICT`, not a numerical failure: all 15 registered checkpoints load, and the available spectral canaries reproduce their frozen outputs. The article must define which set supports its reported P1/P2 results before naming a checkpoint-selection rule. Modal canaries remain `NOT VERIFIED` because the exact historical normalized-V2 model source is absent.

## 4. Spectral and modal neural-network formulation

### 4.1 P3 subsonic coordinates and spectral branch

The canonical atlas uses

\[
\eta=\frac{\alpha}{\sqrt{1-M^2}}, \qquad (M,\eta)\in[0.02,0.98]^2.
\]

The learned spectral branch receives five features

\[
(\hat\eta,\hat M,\hat\eta^2,\hat\eta\hat M,\hat M^2),
\]

uses a `tanh` MLP of width 96 and depth 3, and imposes

\[
c_i=\operatorname{softplus}(f_\theta)+10^{-10}>0.
\]

The spectral loss on local classical anchors is

\[
\mathcal L_{c_i}=\frac1N\sum_j
\left(
\frac{c_{i,\theta}^{(j)}-c_{i,\mathrm{ref}}^{(j)}}
{\max(|c_{i,\mathrm{ref}}^{(j)}|,0.05)}
\right)^2.
\]

### 4.2 P3 subsonic modal branches and physics losses

The final release contains three modal families: 24 `pq_etaaware`, 17 `pQscaled`, and 9 `pq_legacy` charts. They use SiLU MLPs and Fourier features. The dominant architecture is width 256, depth 7, with 12 frequencies; a small set of charts uses width 320/depth 8/14 frequencies or width 384/depth 8/16 frequencies. Exact architecture is chart-specific and is given by `configs/experts/*.json`.

For the `pq` families, the network predicts complex pressure `p` and its physical derivative `q=dp/dy`. With `D=U-c`, `U=tanh(y)`, and `c=i c_i`, the implemented residuals are

\[
r_{\mathrm{compat}}=p_y-q,
\]

\[
r_{\mathrm{ode}}=q_y-\frac{2U_y}{D}q
-\alpha^2\left[1-M^2D^2\right]p.
\]

The far-field conditions at `y=+/-Y` are

\[
q(-Y)-\lambda_-p(-Y)=0,\qquad
q(Y)+\lambda_+p(Y)=0,
\]

where

\[
\lambda_\pm=\alpha\sqrt{1-M^2(\pm1-c)^2}
\]

with a fixed square-root branch. The gauge and centre conditions are `p(0)=1` and `Re[q(0)]=0`. Parity regularisation uses even `Re(p)`, odd `Im(p)`, odd `Re(q)`, and even `Im(q)`.

For `pQscaled`, the network predicts `p` and `Q=q/alpha`. The compatible residuals are

\[
r_{\mathrm{compat}}=\frac{p_y}{\alpha}-Q,
\qquad
r_{\mathrm{ode}}=Q_y-\frac{2U_y}{D}Q
-\alpha\left[1-M^2D^2\right]p,
\]

with consistently scaled boundary conditions. The supervised derivative is still the physical `q=alpha Q`.

The chart-specific physics loss is

\[
\mathcal L_{\mathrm{physics}}=
w_{\mathrm{compat}}\mathcal L_{\mathrm{compat}}
+w_{\mathrm{ode}}\mathcal L_{\mathrm{ode}}
+w_{\mathrm{bc}}\mathcal L_{\mathrm{bc}}
+w_{\mathrm{gauge}}\mathcal L_{\mathrm{gauge}}
+w_{q0}\mathcal L_{q0}
+w_{\mathrm{parity}}\mathcal L_{\mathrm{parity}}.
\]

The weights are chart-specific, not one global tuple. Across the final configurations they use `w_compat=20--60`, `w_ode=1`, `w_bc=30--80`, `w_gauge=100--150`, `w_q_center=2`, and `w_parity=0.2--0.6`.

### 4.3 Direct complex modal supervision in P3

This point is unambiguous. The canonical C50/N720 release is not spectral-only and its modes are not physics-only.

The classical labels are complex `p(y)` and `q(y)`. Both are divided by the same complex classical value `p_classical(0)`. At each field-learning step, two local anchor profiles are selected. For each profile, 64 positions are sampled from `|y|<=12` and 64 from the full stored grid. The relative complex losses are

\[
\mathcal L_p=\frac{1}{B}\sum_b
\frac{\langle|p_\theta-p_\mathrm{ref}|^2\rangle_b}
{\max(\langle|p_\mathrm{ref}|^2\rangle_b,10^{-10})},
\]

\[
\mathcal L_q=\frac{1}{B}\sum_b
\frac{\langle|q_\theta-q_\mathrm{ref}|^2\rangle_b}
{\max(\langle|q_\mathrm{ref}|^2\rangle_b,10^{-10})},
\qquad B=2.
\]

Their weights are `w_p=w_q=1`. Density, velocity components, and `Gamma` may be reconstructed or evaluated, but they are not four additional independent supervised losses in this release.

### 4.4 P3 supersonic formulation

`NOT VERIFIED`. No definitive supersonic release was found in the repository. Consequently the Mach/wavenumber domain, complex `c_r+i c_i` parameterisation, modal representation, boundary conditions, loss normalisation, routing, branch selection, and checkpoint certification cannot be written from local evidence. None of the subsonic formulas above should be copied into a supersonic subsection by analogy.

## 5. Local atlas construction and spectral anchors

The subsonic atlas contains 50 rectangular charts in `(M,eta)`. Its declared global domain is `[0.02,0.98]^2`. The frozen 720 distinct TRAIN anchors span the interior of that domain and appear 864 times after assignment to overlapping local charts. Every anchor contains a positive `ci` label and a corresponding accepted complex modal profile. The audited geometry reports 10--52 local anchors per chart and zero TRAIN/TEST coordinate overlap.

The production router first retains charts whose rectangles contain the point. In an overlap it orders candidates by:

1. smallest rectangle area;
2. smallest normalised squared distance to the rectangle centre;
3. chart identifier.

The tolerance is `5e-10`. Each expert is continuous inside its own chart, but the final code does not impose equality of two experts on every chart seam. The article may claim deterministic overlap resolution and local smoothness; it must not claim enforced global seam continuity.

The older C50/N340 geometry/protocol document is `HISTORICAL ONLY`. It cannot establish the final anchor count, supervision, or routing.

The final rectangles, anchor membership, and routing are directly auditable. The scientific or algorithmic criterion originally used to design every rectangle is not reconstructed by the final release, beyond the frozen geometry itself. A causal claim that the 50-chart decomposition was produced by a particular error threshold or adaptive rule is therefore `NOT VERIFIED`.

## 6. Training strategy and optimisation pipeline

### 6.1 P1/P2

P1 and P2 jointly optimise the spectral and Riccati-modal networks from epoch 1 with Adam, learning rate `1e-3`, gradient clipping at norm 1, and 20,000 epochs. P1 has no classical target. P2 uses paired physics-only and hybrid runs; the two active hybrid additions are `5 L_ci` and `1 L_gamma`. The four hybrid anchors are fixed at `alpha={0.1,0.287,0.52,0.8}`. The exact historical trainer source is missing, so implementation details not independently visible in the retained launcher/residual must remain qualified.

### 6.2 P3 PRIMARY

- Trainable: the chart modal field.
- Spectral value used in physics: a non-trainable inverse-distance interpolation of the chart's local TRAIN `ci` anchors in `(eta,M)`.
- Loss: `L_physics + L_p + L_q`.
- Data: physics collocation points plus only the accepted local subset of the frozen 720 TRAIN anchors.
- Sampling: chart-dependent `n_train`; half of modal spatial samples come from `|y|<=12`, half from the full reference grid.
- Optimiser: AdamW; modal learning rate is `2e-4` for 49 charts and `1.5e-4` for one chart; weight decay `1e-8`; cosine decay to 5% of the initial rate; gradient clip norm 10.
- Budget: chart-specific, from 18,000 to 45,000 steps. Collocation sizes are also chart-specific (4,096, 6,144, or 8,192).
- Selection: minimum pre-update total loss with post-update weights saved as `model_best.pt`; this becomes `model_state.pt`.

### 6.3 P3 PREFIT

- Trainable: spectral `CiAtlasNet` only.
- Frozen: the modal field, by excluding it from the stepped optimiser.
- Loss: `L_ci` only.
- Optimiser: AdamW, learning rate `2e-4`, weight decay `1e-10`.
- Budget: 3,000 full-anchor steps.
- Handoff: the terminal spectral checkpoint, not the minimum-loss checkpoint, is copied to `model_state.pt` and passed to JOINT.

### 6.4 P3 JOINT

- Trainable: modal field and spectral network.
- Loss:

\[
\mathcal L_{\mathrm{joint}}=
\mathcal L_{\mathrm{physics}}
+\mathcal L_p+\mathcal L_q
+1000\,\mathcal L_{c_i}.
\]

- Optimiser: AdamW with field learning rate `5e-5`, spectral learning rate `2e-4`, weight decay `1e-8`, chart-specific step count matching the field budget, cosine decay to 5%, and gradient clip norm 10.
- Selection: minimum pre-update total loss with post-update weights.

All 50 production entries in `ATLAS.json` point to JOINT `model_state.pt` checkpoints. The stage receipts record modal supervision as active for all 50 PRIMARY and all 50 JOINT stages, and inactive for PREFIT. A comment in `configs/experts/ETAEDGE_HM1.json` says modal labels are diagnostic only. That comment is a `CONFLICT`: executed `train_stage.py`, the stage receipts, global modal configuration, and changelog prove that `L_p` and `L_q` were active. The executed evidence prevails.

The release package's native self-test is not wholly portable because its copied package lacks `data/` and `configs/INDEX.tsv`. Equivalent frozen data exist elsewhere in the repository with matching hashes, and all 50 production checkpoints load strictly in the portable validation. This is a packaging limitation, not evidence of a different training protocol.

## 7. Inference and shooting-assisted refinement

### 7.1 Direct PINN inference

Input is a TEST point `(M,alpha)`, converted to `(M,eta)`. The deterministic atlas router selects one chart. The selected JOINT checkpoint returns `ci` and a modal field. No iterative spectral correction is applied. The benchmark measures route plus inference on a Tesla V100-SXM2-32GB, with three repeats. The direct method's spectral and modal outputs are the neural outputs.

### 7.2 PINN-seeded classical shooting

Only the PINN spectral estimate `ci_PINN` seeds the classical shooting search. The PINN-predicted `p` and `q` do not initialise, constrain, or correct the shooting solution.

Short pseudocode:

```text
read the frozen ci_PINN for the same TEST point, budget, and seed
run a one-dimensional Nelder--Mead search from ci_PINN
  initial simplex: ci_PINN and ci_PINN +/- 0.02
  xatol=1e-4, fatol=1e-6, maxfev=80, allowed ci in [0.001,1]
certify the Riccati matching residual (<1e-4)
fit the pressure amplitude on log-amplitude in [-15,5]
certify the modal reconstruction residual (<1e-2)
return the corrected eigenvalue and classical reconstructed mode
```

The CPU shooting time and the previously measured GPU seed latency are kept separate. No measured end-to-end hybrid time is available.

### 7.3 Random-seeded classical shooting

The shooting algorithm and certification are the same. The initial `ci` is drawn independently for each point from `Uniform(0.001,1)` using a deterministic `SeedSequence([seed, point_index])`, for seeds 1234, 2345, and 3456. It has no neural-network budget. Failures remain failures; they are not silently replaced by the classical reference.

### 7.4 Timing boundaries

Direct inference was timed on the V100. Shooting used a Jean Zay CPU partition with one task and one thread; the exact CPU model is `NOT VERIFIED`. Spectral shooting and full-grid modal reconstruction have separate recorded durations. TEST metric calculation is separately recorded. There is no comparable measured runtime for construction of the frozen classical references. Therefore the methods section must not invent a classical timing, combine GPU and CPU components into an unmeasured hybrid latency, or state a hardware-normalised speedup.

## 8. Evaluation protocol and success criteria

### 8.1 Data partitions and leakage

- P3 training uses exactly 720 frozen subsonic TRAIN coordinates and their accepted classical spectral/modal labels.
- The sealed TEST set has 2,000 coordinates and references.
- No distinct, certified P3 validation split is identified by the canonical release; checkpoint selection is based on TRAIN losses. A manuscript claim about a separate validation set is therefore `NOT VERIFIED`.
- The geometry audit found no coordinate overlap between TRAIN anchors and TEST points.
- Model/checkpoint selection uses TRAIN losses only; the production atlas was frozen before final TEST evaluation.
- N680 and N800 packages are anchor-budget ablations. They are not the canonical N720 training set and must not redefine its protocol.
- P4's primary method comparison contains 21 configurations: nine direct (three budgets times three seeds), nine PINN-seeded shooting configurations, and three random-seeded shooting configurations. Broader 30-configuration tables include ablations and must not be described as the primary comparison.
- A definitive supersonic split and leakage audit are `NOT VERIFIED`.

### 8.2 Spectral and modal metrics

For the subsonic TEST point, the spectral metrics are

\[
e_{c_i}^{\mathrm{abs}}=|c_i-c_i^{\mathrm{ref}}|,
\qquad
e_{c_i}^{\mathrm{reg}}=
\frac{|c_i-c_i^{\mathrm{ref}}|}{\max(|c_i^{\mathrm{ref}}|,0.05)},
\]

and

\[
e_{\omega_i}^{\mathrm{abs}}=\alpha|c_i-c_i^{\mathrm{ref}}|.
\]

Modal metrics use `|y|<=12` and a pressure-amplitude mask `|p_ref|>=0.02 max|p_ref|`, with a documented fallback if needed. A single complex scalar aligns prediction to reference:

\[
a=\frac{\int p_\theta^*p_\mathrm{ref}\,dy}
{\int |p_\theta|^2\,dy}.
\]

Relative integral errors and normalised complex overlaps are then computed for `p` and `q`. Derived fields may also be reported, but their evaluation does not imply that they were separately supervised.

### 8.3 Joint success

A subsonic point succeeds only if all six frozen conditions hold:

\[
e_{c_i}^{\mathrm{abs}}\le0.01,
\quad e_{c_i}^{\mathrm{reg}}\le0.10,
\quad e_{\omega_i}^{\mathrm{abs}}\le0.002,
\]

\[
e_p^{\mathrm{rel}}\le0.35,
\quad O_p\ge0.90,
\quad O_q\ge0.80.
\]

`q` relative error is reported but is not a seventh success threshold. Shooting configurations must additionally pass their numerical solver/reconstruction certification. Supersonic success criteria are `NOT VERIFIED`.

These are pointwise acceptance conditions. The canonical evaluator does not impose an additional acceptance threshold on the mean or maximum error over the whole TEST set. Aggregate means, maxima, quantiles, and success counts are reporting quantities for Results, not extra method-selection rules.

### 8.4 Post-hoc modal-coverage rescoring

The V2 rescoring only revisits cases classified as modal-mask coverage failures. It keeps the already found `ci` fixed, extends the reconstruction domain, and applies the same scientific six-condition metric after new numerical certification. The procedure was developed after inspection of TEST behaviour and validated on 27 TRAIN cases. It is therefore a post-hoc sensitivity/correction analysis, not an a-priori blinded success rule and not model selection. This distinction must remain explicit.

## 9. Method facts versus Results facts

The Methods section may state domains, sample counts, architectures, loss definitions, stage budgets, routes, benchmark algorithms, and acceptance thresholds. It should not state achieved success counts, error distributions, relative method rankings, timing gains, or conclusions about accuracy. Those belong in Results.

## 10. Unresolved items blocking a fully definitive section

1. No definitive supersonic atlas release or certification evidence is present locally.
2. No current article-level LaTeX manuscript containing the target section is present locally; only table fragments were found. A line-by-line manuscript comparison is therefore impossible.
3. The P1/P2 historical model/trainer sources are not byte-identical to the recorded sources, so some trainer implementation details cannot be certified from source.
4. P1/P2 terminal fixed-budget checkpoints and registry `model_best.pt` checkpoints conflict as the named publication set.
5. The exact CPU model used for P4 shooting timing is not recorded in the audited evidence.
6. The canonical P3 release copy is missing two package-internal resources required by its native self-test, although frozen equivalents with matching hashes and portable load validation exist locally.

These limitations should be resolved or retained as explicit qualifications; none should be filled by analogy or assumption.
