# Professional repository finishing report

## Scope and outcome

This report closes the professional repository-finishing intervention performed
on 2026-12-20. The intervention improved onboarding, tested one frozen CPU
inference canary per physical regime, made active figure export portable, and
regenerated only the five explicitly active publication figures. It did not
train a model, optimize a checkpoint, run shooting, reconstruct a classical
solution, execute a timing benchmark, or alter frozen scientific data.

The technical changes were committed as
`66714a324ae840bb10c2c7d7969cfd4d8714d6af` and pushed normally to `main`.
Immediately after that push, the local SHA, `refs/heads/main`, and the GitHub API
all returned that exact SHA. Git LFS uploaded 10/10 changed objects (7.3 MB),
and `git lfs status` reported no object remaining to push.

## Repository presentation and onboarding

The root `README.md` now provides:

- a concise scientific description of the compressible Kelvin–Helmholtz
  eigenvalue and eigenmode problem;
- a validated atlas-geometry figure near the top of the page;
- clearly separated canonical and independent-validation populations;
- direct navigation to methodology, model registries, classical references,
  validation evidence, figures, publication assets, and reproducibility status;
- an actually tested minimal Python 3.11 CPU setup;
- targeted Git LFS materialization instructions for the two canaries;
- an explicit distinction between a minimal inference check and full campaign
  reproduction.

The README image was checked from the public GitHub raw endpoint after push. It
returned HTTP 200 with `Content-Type: image/svg+xml`, contained a real
1,324,531-byte SVG, and was not a Git LFS pointer.

The public repository metadata was also verified. The default branch is
`main`, visibility is public, the scientific description is current, and 15
focused topics cover compressible flow, hydrodynamic instability, eigenvalue
problems, PINNs, scientific machine learning, classical shooting, and
reproducible research.

## Clean environment and frozen CPU canaries

A fresh virtual environment was created outside the repository under
`/private/tmp` with Python 3.11.14 on macOS/arm64. The pinned practical
configuration in `requirements/cpu-canary-py311.txt` installed successfully
with PyTorch 2.1.1 and NumPy 1.26.4. This file is a tested active reproduction
configuration, not a reconstruction of either historical training environment.

`scripts/verify/run_cpu_canaries.py` strictly loads and calls existing
historical implementations on one frozen case per regime:

- subsonic `T2000_0000`, routed to `HM2_NEUTRAL2`: PASS, maximum absolute
  archived-metric delta `1.1102230246251565e-15`;
- supersonic REFERENCE target 667, routed to `PINN_09`: PASS, maximum spectral
  delta `2.9802322387695312e-08` against tolerance `5e-5`; modal, mask,
  classification, grid, alignment, and strict-load checks all passed.

The wrapper performs no training, optimization, shooting, or new classical
solve. The lightweight repository suite also passed in the clean environment:
`12 passed, 2 deselected`.

The four LFS objects required by these two representative canaries total
14,248,077 bytes (13.59 MiB). This minimal payload is explicitly distinguished
from a complete checkout and from the approximately 17 GB all-reference scope
reported by the final publication attestation.

## Portable active figure generation

The active vector conversion path now uses one central module,
`scripts/figure_generation/vector_export.py`. It invokes `rsvg-convert` for SVG
to PDF/PNG conversion, writes a standard PNG `pHYs` chunk without resampling,
and verifies dimensions and physical resolution using only the Python standard
library. The former macOS-only `sips` dependency has been removed from active
source code. Installation hints are emitted for macOS, Debian/Ubuntu, and
conda. The implementation is portable by design but was actually executed only
on macOS/arm64 with librsvg 2.61.3 during this intervention.

Only the following five active figures were regenerated, from their existing
scientific sources and intermediate data:

| Figure | Pixel dimensions | Verified PNG resolution |
|---|---:|---:|
| `subsonic_method_success_and_spectral_error` | 2520 × 1170 | 359.9942 dpi |
| `subsonic_acceptance_rescoring_transitions` | 2520 × 1170 | 359.9942 dpi |
| `supersonic_spectral_prediction_accuracy` | 2700 × 1945 | 359.9942 dpi |
| `supersonic_robustness_and_local_failure_structure` | 2700 × 1945 | 359.9942 dpi |
| `complex_eigenmode_reconstruction` | 2700 × 1294 | 359.9942 dpi |

Repository, article, and manuscript-integration copies were synchronized, and
the affected provenance, composition, correction, and asset-sync manifests were
updated with current relative paths and SHA-256 values. Manual inspection of a
representative statistical figure and the complex-eigenmode composition found
no clipping, overlap, or unexplained blank margin.

## Final validation

The following controls passed before the technical commit:

- `python scripts/generate_assets.py --scope all --verify-only`: 303 verified
  outputs, zero copied outputs;
- lightweight clean-environment tests: 12 passed, 2 deselected;
- Python syntax compilation for the active generators and canary wrapper;
- `git diff --check` with no whitespace error;
- five active PNG resolution and synchronization checks;
- all 27 canonical PNG paths named by the manuscript mapping exist;
- active-source search confirms that `sips` is no longer an executable
  dependency;
- GitHub branch/API SHA agreement and an empty Git LFS push queue after the
  first push.

The repository still preserves historical scripts, paths, manifests, and
reports that are intentionally not modernized. Passing two inference canaries
does not certify full training, all historical launchers, full-atlas replay,
classical solver portability, shooting campaigns, or timing benchmarks.

## Remaining author decision

No `LICENSE`, `COPYING`, or `NOTICE` file was added because no licence choice
has been authorized. `LICENSING_PROPOSAL.md` remains the explicit proposal.
Until the authors select and approve a licence, the public repository should be
treated as source-available without a granted reuse licence.

## Final status

- Repository onboarding: **PASS**
- Clean minimal installation: **PASS**
- Frozen subsonic CPU canary: **PASS**
- Frozen supersonic CPU canary: **PASS**
- Active figure regeneration and 360 dpi validation: **PASS**
- Manifest and manuscript-copy synchronization: **PASS**
- GitHub metadata and README image availability: **PASS**
- Normal Git/LFS transfer for the technical commit: **PASS**
- Licence decision: **PENDING AUTHOR DECISION**
