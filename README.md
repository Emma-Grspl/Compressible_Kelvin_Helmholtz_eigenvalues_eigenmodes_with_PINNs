# Compressible Kelvin–Helmholtz eigenvalues and eigenmodes with PINNs

This repository studies the temporal spectral instability of a compressible
shear layer in subsonic and supersonic regimes. The target quantities are the
complex phase speed, its temporal growth rate, and the associated complex
eigenmodes. Local physics-informed neural networks (PINNs) are organized as
parameter-space atlases: a frozen router selects an expert, which predicts the
spectrum and modal fields directly or supplies an initial condition to the
classical shooting solver.

The repository provides executable implementations, trained checkpoints,
classical eigenvalue/eigenmode references, historical and independent method comparisons,
timing evidence, and manuscript-ready figures. It is also a
provenance-preserving scientific archive: frozen datasets, checkpoints,
historical releases, and their manifests are not silently recomputed.

![Validated geometry of the 50-chart subsonic and 17-expert supersonic PINN atlases](assets_article/main/section_04_physics_informed_spectral_atlas/subsection_04_02_atlas_construction_and_routing/subsonic_and_supersonic_atlas_geometry.svg)

*Validated atlas geometry. The subsonic atlas uses 50 local charts and three
modal representations; the supersonic atlas uses 17 routed experts over the
sampled Mach–wavenumber support. See the [full PDF](assets_article/main/section_04_physics_informed_spectral_atlas/subsection_04_02_atlas_construction_and_routing/subsonic_and_supersonic_atlas_geometry.pdf).*

## Key validated populations

| Scope | Exact configuration and population | Joint-success result |
|---|---|---:|
| Canonical subsonic atlas | 50 experts; 720 unique TRAIN eigenpairs; historical sealed TEST of 2,000 points | 1,984 / 2,000 |
| Canonical supersonic REFERENCE atlas | 17 experts; 246 unique training eigenpairs (358 local assignments); FIX1 REFERENCE of 2,000 points | 1,879 / 2,000 |
| Historical subsonic C1 comparison | Development-era evaluation coordinates; direct and PINN-seeded: 9 configurations (`N680`, `N720`, `N800` × seeds 1234, 2345, 3456), 18,000 paired attempts each; random: seeds 11939, 24471, 39077, 6,000 attempts | direct 17,878/18,000; PINN-seeded 17,991/18,000; random 4,580/6,000 |
| Historical supersonic FIX1 release | Development-era REF2000/FIX1 evaluation coordinates; three 2,000-point atlases: `REFERENCE`, `SEED_2345`, `SEED_3456`; 6,000 attempts per method | direct 5,602/6,000; PINN-seeded 5,847/6,000; random 3,079/6,000 |

These are different populations and protocols. The historical rows above are
not independent post-freeze coordinates.

## Independent post-freeze validation

The frozen P2 primary releases use 1,000 subsonic coordinates and 999 scorable
supersonic coordinates. The canonical-budget comparisons are direct SUB
2,979/3,000, PINN-seeded SUB 3,000/3,000, direct SUP 2,806/2,997, PINN-seeded
SUP 2,943/2,997, nearest-anchor SUP 983/999, IDW SUP 965/999, and random
SUB/SUP 2,304/3,000 and 1,577/2,997. The independent all-nine subsonic direct
aggregate is 8,939/9,000 and is a distinct configuration aggregate.
`P2_SUP_0571` remains ambiguous and is not substituted. See the [claim-to-evidence
register](documentation/publication/CLAIM_EVIDENCE_REGISTER.md) for exact rows,
filters, source hashes and limitations.

They do not establish an equal-accuracy speedup, a global stability boundary, or
physical certification from prediction metrics alone.

## Start here

- [Physical and numerical methodology](documentation/methodology/README.md)
- [Canonical models and scientific assets](CANONICAL_ASSETS.md)
- [Subsonic](subsonic/atlas/README.md) and [supersonic](supersonic/atlas/README.md) model registries
- [Classical references](supersonic/classical/README.md) and the [subsonic data index](subsonic/data/README.md)
- [Independent validation](documentation/complementary_scientific_validation/README.md) and [claim-to-evidence register](documentation/publication/CLAIM_EVIDENCE_REGISTER.md)
- [Active figures](figures/README.md) and [publication assets](assets_article/README.md)
- [Reproducibility status and tested CPU canaries](REPRODUCIBILITY.md)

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

## Tested minimal CPU setup

There is no single *historically certified* environment for both regimes. The
following practical environment was installed from scratch and both frozen CPU
canaries passed on macOS/arm64 with Python 3.11.14, PyTorch 2.1.1, and NumPy
1.26.4. The active requirement file is a tested reproduction configuration,
not an invented historical lock; preserved historical specifications remain in
the regime trees.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone \
  https://github.com/Emma-Grspl/Compressible_Kelvin_Helmholtz_eigenvalues_eigenmodes_with_PINNs.git
cd Compressible_Kelvin_Helmholtz_eigenvalues_eigenmodes_with_PINNs

python3.11 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/cpu-canary-py311.txt
```

Fetch only the four LFS objects used by the first representative canary in each
regime (14,248,077 bytes, 13.588025 MiB total; computed from the committed LFS
pointers):

```bash
git lfs pull --exclude="" --include="subsonic/atlas/models/p3_atlas/checkpoints/HM2_NEUTRAL2/joint/model_state.pt,subsonic/data/p3/sealed_test2000_v1/labels/T2000_0000.npz,supersonic/atlas/checkpoints/REFERENCE/PINN_09/selected_checkpoint.pt,supersonic/experiments/runtime/WORK/KH_SUP_REF2000_V1/references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/points/ID0667/mode_strict.npz"
```

Run the pointer-safe metadata tier first. It does not open LFS-managed
checkpoints or figures:

```bash
python scripts/verify/verify_tiers.py --list
python scripts/verify/verify_tiers.py --mode metadata
python -m pytest -m metadata -q
```

After materializing exactly the four allowlisted objects above, including the
classical reference mode consumed through the `supersonic/classical/references/REF2000_FIX1`
symlink, strictly load
the two historical models and reproduce their archived CPU canaries:

```bash
python scripts/verify/verify_tiers.py --mode canary --check-inputs
python scripts/verify/run_cpu_canaries.py --regime all
```

The subsonic example is `T2000_0000` routed to `HM2_NEUTRAL2`; the supersonic
example is REFERENCE target 667 routed to `PINN_09`. The wrapper calls the
preserved validators and strict state-dictionary loading; it performs no
training, optimization, shooting, or new classical solve. To materialize the
complete current archive instead, run `git lfs pull`. The final publication
attestation reports an approximately 17 GB all-reference LFS scope; transfer
volume depends on the selected refs and the local LFS cache.

No repository command installs dependencies implicitly. Figure conversion
additionally requires `rsvg-convert` from librsvg; the scripts print
platform-specific installation hints if it is missing.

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

The minimal cross-regime command above calls the subsonic strict-loading
validator and the historical supersonic F04 inference adapter on one archived
case per regime. For the larger subsonic historical validation scope:

```bash
python subsonic/scripts/verify/validate_local_inference.py --skip-all-frozen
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
# Pointer-safe metadata checks; no LFS materialization
python -m pytest -m metadata -q

# Existing figure outputs, once their LFS inputs are materialized
python -m pytest -m figure -q

# Canonical checkpoint registry hashes, once 65+17 paths are materialized
python -m pytest -m checkpoint_integrity -q

# Complete local integrity pass; requires all Git LFS objects
python -m pytest -q
```

Missing large artifacts are failures in exhaustive mode, not silent skips.
Historical solver and inference canaries retain their original tolerances.

Installation and two reproduced canaries are not equivalent to a full campaign
reproduction or a complete archive-integrity audit. See
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the exact distinction.

## Licence status

No project licence has been approved or found in the repository history. The
repository is therefore currently unlicensed. Do not assume that public access
grants reuse rights. A concrete code/documentation/data split and the decisions
still required from the rights holders are documented in
`documentation/publication/LICENSING_PROPOSAL.md`. Publication metadata,
authorship, affiliations, DOI, and citation records are likewise not invented.
