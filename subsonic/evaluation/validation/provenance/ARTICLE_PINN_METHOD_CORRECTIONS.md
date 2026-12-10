# Corrections required in the current manuscript

Audit date: 2026-11-24.

## Manuscript availability

No current article-level LaTeX source containing a `Physics-informed spectral atlas` section was found in the repository. The only local `.tex` files are table fragments. Therefore exact manuscript filenames and line numbers cannot be supplied, and no line-by-line comparison was possible. The corrections below are semantic search-and-replace instructions to apply when the current manuscript source is made available.

Status: `NOT VERIFIED` for the current wording as a whole; `CONFIRMED` for the scientific corrections against the canonical local sources.

## Critical scientific corrections

### C1 — P3 modes are not physics-only

**Find any statement equivalent to:**

> The subsonic atlas modal fields are trained only through the physical constraints.

**Replace with:**

> In the canonical C50/N720 release, the modal field is trained with the physical residuals and direct complex supervision of the classical pressure (p) and its derivative (q=dp/dy) during PRIMARY and JOINT. PREFIT trains only the spectral branch while the modal field is fixed.

**Evidence:** `C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/scripts/train_stage.py`, lines 83–90 and 103–125; `source/runtime/modal_supervision.py`, lines 1–71; `configs/global/modal_supervision.json`, lines 1–19.  
**Status:** `CONFIRMED`.

### C2 — State exactly three supervised quantities for P3

**Remove:** wording that describes `rho`, `u`, `v`, and `Gamma` as four independent supervised modal losses.

**Use:**

\[
\mathcal L_{c_i},\qquad \mathcal L_p,\qquad \mathcal L_q.
\]

The other physical fields can be reconstructed and evaluated, but the canonical training code directly supervises only `ci`, complex `p`, and complex physical `q`.

**Evidence:** `scripts/train_stage.py`, lines 105–117; `source/runtime/modal_supervision.py`, lines 45–71.  
**Status:** `CONFIRMED`.

### C3 — Use the final C50/N720 protocol

**Remove or mark historical:** any final-method description based on C49/N340, 49 experts, or 340 anchors.

**Use:** 50 charts, 720 distinct fixed TRAIN anchors, 864 local chart uses, and spectral plus complex modal supervision.

**Evidence:** `configs/global/training.json`, lines 1–13; production `ATLAS.json`.  
**Status:** C50/N720 `CONFIRMED`; C49/N340 `HISTORICAL ONLY`.

### C4 — Correct the three P3 training stages

Use the following division:

- PRIMARY: modal field trainable; local-anchor IDW `ci` supplied to physics; `L_physics + L_p + L_q`.
- PREFIT: modal field fixed; spectral branch trainable; `L_ci`; 3,000 steps; terminal checkpoint passed forward.
- JOINT: modal and spectral branches trainable; `L_physics + L_p + L_q + 1000 L_ci`.

Do not describe PRIMARY as unsupervised modal physics, PREFIT as joint training, or JOINT as spectral-only fine tuning.

**Evidence:** `scripts/train_stage.py`, lines 69–136 and expert configurations.  
**Status:** `CONFIRMED`.

### C5 — Do not claim global seam continuity

**Replace:** “the overlapping atlas is globally continuous” or equivalent.

**With:** “each expert is continuous locally, and a deterministic rule selects one expert in an overlap.”

The executed code does not impose equality of neighbouring experts on every seam.

**Evidence:** production `ATLAS.json`; `scripts/evaluation_core.py`, expert-selection function; no seam-matching loss in `train_stage.py`.  
**Status:** deterministic routing `CONFIRMED`; globally enforced continuity `NOT VERIFIED`.

### C6 — Correct the overlap routing rule

If routing is described generically as “nearest expert”, replace it with the actual priority:

1. charts containing the point;
2. smallest chart area;
3. smallest normalised squared distance to the chart centre;
4. chart identifier.

The geometric tolerance is `5e-10`.

**Status:** `CONFIRMED`.

### C7 — Distinguish the P1/P2 Riccati variable from P3 `q`

For P1/P2, the modal output is the complex logarithmic derivative (gamma=p_y/p=\kappa+i q_R). For P3, `q` is the physical derivative (dp/dy), or `Q=q/alpha` in the scaled family. Avoid using the same unexplained symbol `q` for both meanings.

**Status:** `CONFIRMED`.

### C8 — State P2 hybrid supervision as spectral and modal

P2 hybrid uses four anchors at `alpha={0.1,0.287,0.52,0.8}`, with `w_ci=5` and `w_gamma=1`; the complex Riccati supervision is applied on 97 spatial points at every epoch. The physics-only paired configuration sets both weights to zero.

**Evidence:** P2 frozen launcher, lines 30–35, 56–66, and 263–275.  
**Status:** `CONFIRMED`.

### C9 — Resolve the P1/P2 checkpoint name before publication

Do not simultaneously call `model_best.pt` the definitive P1/P2 checkpoint and describe the experiment as evaluated at the fixed epoch-20,000 terminal checkpoint. The frozen reports identify the fixed-budget terminal outputs, while `models/MODEL_REGISTRY.csv` registers non-terminal best checkpoints.

**Required decision:** identify which checkpoint set underlies each table/figure in the manuscript, then state the selection rule per result.

**Status:** `CONFLICT`.

### C10 — Do not overstate P1/P2 source reproducibility

The retained launchers, exact residual, frozen outputs, and spectral canaries are available. The byte-identical historical model/trainer source is not. Do not state that every historical P1/P2 implementation detail has been independently re-executed locally. Modal canaries remain unverified.

**Status:** `NOT VERIFIED` for exact historical source and modal canaries.

## P4 method corrections

### C11 — Only the PINN eigenvalue seeds shooting

**Remove:** any claim that the PINN-predicted eigenmode is supplied to the classical shooting solver.

**Use:** the PINN `ci` initialises the one-dimensional search. The classical solver then corrects the eigenvalue and independently reconstructs the mode. PINN `p,q` are direct predictions/diagnostics only.

**Evidence:** final PINN-seeded `run_test.py`, seed loading/search and reconstruction sections.  
**Status:** `CONFIRMED`.

### C12 — Use shooting, not an obsolete GEP method

The final three-method comparison is direct PINN, PINN-seeded classical shooting, and random-seeded classical shooting. Do not describe the final correction stage as a GEP if an older draft does so.

**Status:** `CONFIRMED`.

### C13 — Keep timing scopes separate

Do not report an unmeasured hybrid end-to-end time. Direct routing/inference was measured on a Tesla V100-SXM2-32GB. CPU spectral shooting and full-grid reconstruction were measured separately, and seed latency was recorded separately. The exact CPU model and a comparable classical-reference-generation runtime are unavailable.

**Status:** direct hardware and scope `CONFIRMED`; exact CPU model and combined hybrid latency `NOT VERIFIED`.

### C14 — Do not give random shooting a neural anchor budget

Direct and PINN-seeded configurations are paired by atlas budget and seed. Random shooting has three random seeds and no neural anchor budget. Avoid tables or prose that imply otherwise.

**Status:** `CONFIRMED`.

### C15 — Describe rescoring as post-hoc

The V2 modal-coverage procedure was developed after TEST inspection. It keeps the accepted `ci` fixed and redoes an extended classical modal reconstruction for selected coverage failures. Present it as a post-hoc sensitivity/correction analysis validated on TRAIN cases, not as an a-priori blinded criterion, model-selection stage, or spectral correction.

**Status:** `CONFIRMED` for the procedure; any a-priori claim is a `CONFLICT`.

## Evaluation corrections

### C16 — Use the exact six subsonic conditions

A joint success requires all of:

\[
|\Delta c_i|\le0.01,
\quad
\frac{|\Delta c_i|}{\max(|c_i^{\rm ref}|,0.05)}\le0.10,
\quad
\alpha|\Delta c_i|\le0.002,
\]

\[
e_p^{\rm rel}\le0.35,
\quad O_p\ge0.90,
\quad O_q\ge0.80.
\]

`q` relative error is reported but is not an additional pass/fail condition. Shooting also requires numerical certification.

**Status:** `CONFIRMED`.

### C17 — Separate supervision variables from evaluation variables

The evaluation can include `p`, `q`, and derived `rho,u,v,Gamma`; this does not mean all were training labels. Keep training-loss and evaluation-metric lists distinct.

**Status:** `CONFIRMED`.

### C18 — Keep methods free of performance claims

Move achieved success counts, error distributions, failure locations, timing ratios, and claims that one method is more accurate or robust to Results. Methods may retain dataset sizes, algorithmic budgets, repeats, and acceptance thresholds.

## Supersonic content

Any detailed supersonic architecture, chart geometry, anchors, boundary conditions, loss, routing, checkpoint certification, or success threshold must currently carry `% TODO: VERIFY`. No definitive local release was found. Do not write “the same protocol is used in the supersonic regime” unless a separate canonical release proves it.

Status: `NOT VERIFIED`.

## Figure and caption corrections

1. `training_schematics_p1_p2_p3_article`: make JOINT explicitly read “physics + spectral `ci` + complex modal `p,q`” at the next authorised figure revision.
2. `p3_routing_article`: its current content is rectangles plus checkpoint-selection distribution, not a complete routing flowchart. Correct either the figure content or the caption/catalog role.
3. Keep P1/P2/P3/P4 performance figures in Results, not as evidence inside the method definition.
4. Do not add a supersonic schematic until a definitive source release exists.

## Missing LaTeX cross-references

Because the manuscript source is absent, equation labels, section labels, bibliography keys, and figure references cannot be checked. Once supplied, verify references to:

- the governing compressible pressure equation;
- the definition of `eta`;
- the classical solver and accepted-label provenance;
- the modal alignment metric;
- the six success criteria;
- GEN-01 and P3-04 captions;
- the Supplementary optimiser/configuration tables.
