# Compressible Kelvin–Helmholtz eigenvalues and eigenmodes with PINNs

This repository is the unified, provenance-preserving record of numerical work
on the spectral instability of compressible shear layers in subsonic and
supersonic regimes. It combines certified classical references, local
physics-informed neural-network experts, deterministic atlas routing, direct
neural inference, PINN-seeded classical shooting, independent validation,
computational timing, and publication assets.

The repository is a scientific archive as well as an executable code base.
Frozen datasets, checkpoints, historical releases, and their manifests are not
silently recomputed. Active navigation uses descriptive English names; original
campaign identifiers remain available in provenance records and immutable
historical trees.

## Scientific scope

The two regimes share a compressible shear-layer eigenvalue problem but use
separately validated classical and neural implementations. `subsonic/` contains
the historical fixed-Mach and atlas studies below the sonic transition;
`supersonic/` contains the seventeen-expert supersonic atlas, FIX1 classical
references, modal reconstruction, and shooting benchmarks. The repository does
not infer a global stability boundary from sampled reference supports.

Classical solvers integrate the governing pressure formulation and determine a
complex phase speed through shooting or fixed-root evaluation. Neural experts
approximate spectral quantities and modal fields over local parameter domains.
A frozen router assigns coordinates to experts. Direct inference evaluates the
selected expert; hybrid inference uses a neural or classical anchor as the
initialization of the historical classical solver. Numerical convergence,
spectral acceptance, and modal certification remain distinct gates.

## Repository map

- `subsonic/`: subsonic classical data, 50-expert canonical atlas, retained P1/P2
  models, evaluation, source implementations, and provenance.
- `supersonic/`: supersonic classical references, 17-expert REFERENCE atlas plus
  replicated atlases, shooting benchmarks, evaluations, and provenance.
- `documentation/`: methodology, audits, validation releases, migration records,
  and restructuring evidence.
- `data/figure_sources/`: machine-readable figure provenance.
- `scripts/`: active repository and publication-asset utilities.
- `figures/`, `subsonic/figures/`, `supersonic/figures/`: graphical outputs only.
- `assets_article/`: title-free manuscript-integration copies generated from the
  active article collections.
- `test/`: lightweight repository checks and exhaustive local integrity checks.

See [`REPOSITORY_STRUCTURE.md`](REPOSITORY_STRUCTURE.md) for the exact layout.

## Models and data

Canonical subsonic model identities and hashes are listed in
`subsonic/atlas/models/MODEL_REGISTRY.csv`. The registry covers 50 canonical
atlas experts and 15 earlier P1/P2 canonical models. Supersonic model identities,
configurations, routing domains, and hashes are listed in
`supersonic/provenance/manifests/MODEL_REGISTRY.csv`; the REFERENCE atlas contains
17 canonical experts.

Classical TRAIN and sealed TEST data remain in the regime-specific scientific
trees. Large binary objects are managed by Git LFS. Run `git lfs pull` before
exhaustive validation.

## Software environments

There is no single historically certified environment for both regimes. Do not
replace the preserved regime-specific specifications with a newly invented lock.
The reconstructed subsonic environment is
`subsonic/reports/source_repository/environment.yml`; supersonic dependencies and
executed configurations are preserved beside the pipeline trainers and release
manifests. A practical local setup is:

```bash
python3 -m venv .venv
source .venv/bin/activate
# Install only a reviewed regime-specific dependency specification.
git lfs pull
```

No repository command automatically installs dependencies.

## Publication assets

```bash
python scripts/generate_assets.py --scope all --verify-only
python scripts/generate_assets.py --scope publication
python scripts/generate_assets.py --scope subsonic
python scripts/generate_assets.py --scope supersonic
python scripts/generate_assets.py --scope cross-regime
python scripts/generate_assets.py --scope supplementary
python scripts/generate_assets.py --figure complex_eigenmode_reconstruction
```

The active materializer copies frozen validated exports byte-for-byte and checks
their SHA-256 values. It never trains, shoots, or regenerates a reference. The
original plotting implementations and numerical inputs are preserved beside the
historical release manifests referenced by
`data/figure_sources/figure_provenance_registry.csv`.

All new or actively maintained plotting code must use
`scripts/figure_generation/kh_publication_style.py` or the matching `.mplstyle`.
Publication figures are title-free, use DejaVu Sans, 20 pt legends, semantic
method colors, and PDF/PNG/SVG exports.

The targeted closeout generators avoid a global regeneration:

```bash
python3 -B scripts/figure_generation/regenerate_critical_figures_svg.py \
  --output /private/tmp/kh_critical_fast --synchronize
python3 -B scripts/figure_generation/compose_complex_eigenmode_publication.py
```

They consume frozen data or validated SVG sources and do not run scientific
models or solvers. See `documentation/publication/FINAL_PUBLICATION_CLOSEOUT_REPORT.md`.

## Representative read-only workflows

Subsonic strict-loading and CPU-inference canaries are implemented by
`subsonic/scripts/verify/validate_local_inference.py`. Supersonic trainers and
resolved configurations are under `supersonic/scripts/pipelines/`; canonical
checkpoint paths are resolved through the model registry. Always use strict
state-dictionary loading and the architecture paired with the checkpoint.

```bash
python subsonic/scripts/verify/validate_local_inference.py --skip-all-frozen
python -m pytest -m "not exhaustive" -q
```

Classical and shooting entry points are preserved in `subsonic/classical/`,
`subsonic/scripts/source/`, `supersonic/classical/`, and
`supersonic/benchmarks/shooting/`. Their exact inputs, tolerances, seeds, and
fallback policies are documented in the corresponding release manifests and in
`documentation/methodology/`. No generic wrapper is advertised because the two
regimes do not share one certified command-line contract. Use the existing
certified canary commands referenced by the regime reports rather than changing
defaults or recomputing a dataset.

## Validation modes

```bash
# CPU-only CI/smoke checks; no scientific recomputation
python -m pytest -m "not exhaustive" -q

# Full local integrity pass; requires all Git LFS objects
python -m pytest -q
```

Missing large artifacts are failures in exhaustive mode, not silent skips.
Historical solver and inference canaries retain their original tolerances.

Start with [`documentation/README.md`](documentation/README.md), then consult
the regime README files and the final handover report under
`documentation/repository_restructuring/`.

## Licence status

No project licence has been approved or found in the repository history. The
repository is therefore currently unlicensed. Do not assume that public access
grants reuse rights. A concrete code/documentation/data split and the decisions
still required from the rights holders are documented in
`documentation/publication/LICENSING_PROPOSAL.md`. Publication metadata,
authorship, affiliations, DOI, and citation records are likewise not invented.
