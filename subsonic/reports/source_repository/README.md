# Learning subsonic Kelvin-Helmholtz instability

![Repository overview](assets/showcase/summary_diagrams/repository_banner.png)

This repository contains the frozen data, selected models, validation evidence, and reproducible figure pipeline for a study of the compressible Kelvin-Helmholtz instability on the subsonic spectral branch. It combines classical stability calculations, physics-informed neural networks (PINNs), a deterministic atlas of 50 local experts, and shooting methods initialized from PINN predictions.

The repository is organized for scientific traceability. Historical results are preserved; portable adapters and verification scripts make the validated parts usable locally without retraining or silently rewriting frozen campaign files.

## Physical problem

Kelvin-Helmholtz instability arises when velocity shear amplifies perturbations at an interface or across a shear layer. Here the objective is to recover unstable spectral values and complex eigenmodes over a normalized subsonic parameter domain. Classical solvers provide the reference eigenpairs; PINNs learn fixed-point and parametric representations while enforcing the governing equations, boundary conditions, matching conditions, and normalization constraints.

The study asks four practical questions:

- Can a physics-only PINN recover a fixed unstable eigenpair consistently across random seeds?
- How does parametric generalization change when sparse classical spectral anchors are added?
- Can a deterministic atlas of local PINN experts cover the full sealed TEST domain while preserving modal fidelity?
- How do direct PINN inference, PINN-seeded shooting, and random-seeded shooting compare under the frozen evaluation protocol?

## Scientific progression: P0-P4

![P0 to P4 scientific workflow](assets/showcase/summary_diagrams/p0_p4_workflow.png)

- **P0 - Classical references.** A canonical set of 720 TRAIN and 2,000 sealed TEST modal profiles, with convergence, continuity, and numerical-quality evidence.
- **P1 - Fixed-point physics-only PINNs.** Five selected checkpoints, one per seed, together with frozen training, physics, spectral, and independent modal diagnostics.
- **P2 - Parametric branches and hybrid supervision.** Five physics-only and five hybrid checkpoints along a fixed-Mach alpha branch; the hybrid variant uses four classical spectral anchors.
- **P3 - Deterministic 50-expert atlas.** Fifty canonical `joint/model_state.pt` checkpoints routed by the frozen atlas metadata and evaluated against 2,000 P3-specific sealed references.
- **P4 - Method comparison.** Frozen direct-PINN, PINN-seeded-shooting, and random-shooting evaluations across 21 audited configurations.

## PINN and atlas methodology

P1 and P2 use Riccati-form PINNs with physical residuals and boundary/matching constraints. P1 is a fixed-point physics-only problem. P2 extends the model along a parameter branch and compares physics-only training with hybrid supervision from four classical spectral anchors.

P3 partitions the subsonic domain into overlapping charts. A sealed TEST point is transformed to the atlas coordinates, routed deterministically using the frozen `ATLAS.json` contract, and evaluated with the selected joint checkpoint. TEST points are evaluated only; they are never used to train the experts.

![P3 deterministic routing](assets/showcase/summary_diagrams/p3_atlas_routing_explainer.png)

The local path adapter in `src/atlas/paths.py` resolves the frozen atlas metadata to `models/p3_atlas/checkpoints` without modifying historical `ATLAS.json` files.

## Validated results

![Validated results summary](assets/showcase/summary_diagrams/validated_results_summary.png)

The frozen controls currently validated in the repository are:

| Part | Validated result |
|---|---|
| P0 | 720 classical TRAIN profiles and 2,000 classical sealed TEST profiles |
| P1/P2 | 5 P1 and 10 P2 selected checkpoints; all 15 load strictly on the validated local CPU environment |
| P3 | 1,984/2,000 historical joint spectral/modal successes (99.2%); all 50 atlas checkpoints load strictly |
| P4 direct PINN | 17,878/18,000 joint successes |
| P4 PINN-seeded shooting | 17,978/18,000 joint successes |
| P4 random shooting | 5,363/6,000 joint successes |
| P4 audit | 42,000 frozen evaluations, 834 rescoring promotions, 21 configurations |

Robust spectral success and joint spectral/modal success are distinct metrics. The values above are joint counts where stated; no result is reclassified by this README.

## Installation

`environment.yml` is a reconstructed macOS-compatible environment description, not the missing historical lock file. Create an isolated environment from the repository root:

```bash
conda env create -f environment.yml
conda activate kh-article-subsonic
```

The environment requests Python 3.10-3.12, NumPy, SciPy, pandas, Matplotlib, PyYAML, PyTorch, h5py, and pytest. The completed local inference audit used Python 3.11.14, PyTorch 2.1.1, and NumPy 1.26.4 on Apple arm64 CPU. MPS was built but unavailable in that process, so MPS compatibility remains `NOT_TESTED`.

## Reproduction and verification

Run the non-destructive repository and asset checks from the repository root:

```bash
python scripts/verify/verify_repository.py
python scripts/verify/verify_final_assets.py
```

With PyTorch available in the active isolated environment, reproduce the local checkpoint and canary audit:

```bash
MPLCONFIGDIR=/private/tmp/kh_mpl python scripts/verify/validate_local_inference.py
```

This validator loads all 65 selected checkpoints strictly and executes three P1/P2 and three routed P3 CPU canaries. It does not retrain a model, rerun all 2,000 P3 inferences, or repeat the 42,000 P4 evaluations.

Key reports:

- [Scientific validation](validation/scientific/SCIENTIFIC_VALIDATION.json)
- [Local inference summary](validation/local_inference_20261122/SUMMARY.md)
- [Checkpoint loadability inventory](validation/local_inference_20261122/CHECKPOINT_LOADABILITY.csv)
- [Final asset QA](validation/scientific_assets_20261123/FINAL_ASSET_QA.json)
- [Migration SHA256 verification](validation/integrity/MIGRATION_SHA256_VERIFICATION.json)
- [Repository file manifest](reproducibility/FILE_MANIFEST_SHA256.csv)

## Repository organization

```text
src/                 maintained classical, PINN, atlas, and evaluation code
configs/             P0-P4 configuration entry points and conventions
data/classical/      canonical TRAIN 720 and sealed TEST 2,000 profiles
data/p1..p4/         part-specific data and metadata
models/              5 P1, 10 P2, and 50 P3 selected checkpoints
results/p0..p4/      frozen campaign snapshots and article result tables
results/uncertainty/ frozen convergence, continuity, modal, and P4 audits
figures/, tables/    canonical publication figures and source-backed tables
assets/              asset catalogue, manifests, and lightweight showcase files
manuscript/          editorial figure-selection and visual-review material
validation/          integrity, scientific, inference, provenance, and QA evidence
reproducibility/     file manifests and article-to-source mappings
scripts/             reproduction, figure, table, and verification entry points
```

Frozen campaign directories intentionally retain their historical internal layout. Absolute Jean Zay paths remain provenance only and are not runtime dependencies of the portable validators.

## Reference-data convention

The classical and P3-specific sealed references are separate scientific contracts and must not be substituted automatically. Their 2,000 mapped profiles share byte-identical arrays for `p`, `q`, `rho`, `u`, `v`, and `y`, while the P3 NPZ schema also contains `Mach`, `alpha`, `ci`, `eta`, and `test_id`. See `docs/limitations/P3_TEST_PROFILE_EQUIVALENCE.md`.

## Documented limitations

- P1/P2 modal canaries are `NOT_TESTED`: the historical normalized V2 reconstruction source required by the frozen validator is absent, and no substitute architecture is treated as scientific evidence.
- The Blumen comparison is available with 351 provenance-checked historical digitized coordinates and classical shooting contours. Digitization uncertainty remains unquantified because the original publication image calibration and repeat-picking records were not found; no error bars are invented.
- A cross-method cost-accuracy plot is blocked because the timing exports mix GPU direct inference, GPU seed generation, CPU shooting, and partial end-to-end protocols.
- P3 reports historical joint success; it does not establish a new modal-uncertainty model.
- The native historical test suites contain packaging/smoke-test failures documented separately; these do not invalidate strict loading of the 65 selected checkpoints or the six executed canaries.
- No license or author metadata was present. A license, authors, affiliations, ORCIDs, version, and DOI must be supplied before public release.

## Figures and editorial status

The current proposal is documented in the [figure-selection proposal](manuscript/FIGURE_SELECTION_PROPOSAL.md), with the complete [50-entry decision table](manuscript/FIGURE_SELECTION.csv) and [visual contact sheets](manuscript/FIGURE_REVIEW_INDEX.md). These are review materials only: final figure selection and title-free manuscript exports still require author approval.

No GitHub remote is configured, and this preparation does not create a commit or publish the repository.
