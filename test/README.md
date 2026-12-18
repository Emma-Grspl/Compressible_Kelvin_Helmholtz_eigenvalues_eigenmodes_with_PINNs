# Reproducibility tests

This directory contains repository-organization, publication-asset, manifest,
and scientific-integrity tests. The smoke suite is CPU-only and performs no
training, shooting, optimization, or classical reference generation.

Run the continuous-integration subset with:

```bash
python -m pytest -m "not exhaustive" -q
```

Run the complete local integrity pass, after retrieving all Git LFS objects and
activating the regime-specific historical environments, with:

```bash
python -m pytest -q
```

The exhaustive marker includes a full SHA-256 pass over the preserved
repository. Strict model loading and numerical canaries remain delegated to the
frozen regime validators so the historical architectures and tolerances are not
reimplemented with new assumptions.
