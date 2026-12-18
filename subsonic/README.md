# Subsonic regime

This tree contains subsonic compressible Kelvin–Helmholtz classical references,
neural models, atlas evaluation, shooting studies, and provenance.

- `classical/`: governing formulation and historical solver sources.
- `atlas/`: model registry and trained checkpoints, including the 50-expert
  canonical atlas and 15 retained P1/P2 models.
- `configs/`: frozen experiment configurations; historical identifiers remain
  because they are part of provenance.
- `data/`: classical TRAIN/TEST data, literature comparisons, and scored outputs.
- `evaluation/` and `experiments/`: reproducibility, uncertainty, independent
  validation, and completed campaigns.
- `scripts/`: preserved source, verification, and reproduction entry points.
- `figures/`: active graphical outputs only.
- `provenance/historical_figure_tree/`: byte-preserved former figure release and
  original generators.

Use the model registry for checkpoint paths and hashes. Do not infer the physical
instability domain from training supports, and do not replace N720 fixed-budget
comparisons with configurations from a different supervision budget.
