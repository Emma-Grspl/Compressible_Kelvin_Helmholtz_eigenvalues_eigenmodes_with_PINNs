# Supersonic regime

This tree contains the FIX1 classical reference support, seventeen-expert neural
atlas, replicated atlases, routing, direct inference, modal reconstruction, and
shooting benchmarks for the supersonic regime.

- `classical/references/`: classical reference datasets and certificates.
- `atlas/checkpoints/`: selected and initial checkpoints; authoritative identities
  are in `provenance/manifests/`.
- `scripts/pipelines/`: actual trainers, resolved configurations, and routing
  dependencies used by the frozen release.
- `evaluation/` and `experiments/`: pointwise results, robustness, ablation, and
  historical runtime work.
- `benchmarks/shooting/`: classical initialization and certification benchmarks.
- `figures/`: active graphical outputs only.
- `provenance/historical_figure_tree/`: byte-preserved former article-asset tree,
  including original plotting scripts, captions, and manifests.

FIX1 samples an unstable reference support; it does not certify a global neutral
curve. Numerical convergence, spectral S5 acceptance, modal S8 certification,
and joint success are separate statuses.
