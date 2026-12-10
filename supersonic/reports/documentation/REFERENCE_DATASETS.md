# Reference datasets

REF2000 FIX1 contains 2,000 unique `(Mach, alpha)` coordinates, spectral values, mode-file identity, mode SHA-256, grid size, certificates, and residual/certification fields. The canonical CSV hash is fixed in the root README. The full mode bank is accessed through `03_REFERENCES/REF2000_FIX1`.

Training datasets and modal indices are stored content-addressably under `02_PIPELINES/SHARED_DEPENDENCIES`. Training anchors and FIX1 targets are different roles even where coordinates overlap. REF2000 was used during development and atlas selection, so evaluation results measure the frozen protocol rather than an untouched hold-out claim.
