# Reproducibility tests

This directory contains tiered repository-organization, publication-asset,
manifest and scientific-integrity tests. The metadata tier is pointer-safe and
performs no training, shooting, optimization, classical reference generation or
binary checkpoint/figure loading.

List the available tiers without running them:

```bash
python scripts/verify/verify_tiers.py --list
```

Run the pointer-safe metadata tier:

```bash
python scripts/verify/verify_tiers.py --mode metadata
python -m pytest -m metadata -q
```

Run the bounded frozen canaries only after materializing their four-object
allowlist:

```bash
python scripts/verify/verify_tiers.py --mode canary --dry-run
python scripts/verify/verify_tiers.py --mode canary --check-inputs
python scripts/verify/run_cpu_canaries.py --regime all
```

Run figure or canonical-checkpoint tiers only when their explicit LFS inputs
are materialized:

```bash
python -m pytest -m figure -q
python -m pytest -m checkpoint_integrity -q
```

Run the complete local integrity pass only after retrieving all Git LFS objects
and activating the regime-specific historical environments:

```bash
python -m pytest -q
```

The exhaustive marker includes a full SHA-256 pass over the preserved
repository. Strict model loading and numerical canaries remain delegated to the
frozen regime validators so the historical architectures and tolerances are not
reimplemented with new assumptions. A skipped tier is `NOT_RUN`, not a pass.
