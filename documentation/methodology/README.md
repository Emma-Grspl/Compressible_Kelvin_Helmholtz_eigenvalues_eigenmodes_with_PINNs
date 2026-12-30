# Methodology documentation

This active index routes readers to verified regime-specific formulations and
protocol records. It does not merge the two solvers or infer a common training
environment. Historical source files and French handover records remain
unchanged.

## Physical and classical formulation

- [Supersonic physical model](../../supersonic/reports/documentation/PHYSICAL_MODEL.md)
- [Supersonic classical-reference audit](../../supersonic/reports/documentation/MANUSCRIPT_AUDITS/SECTION_03_CLASSICAL_REFERENCE_AUDIT.md)
- [Supersonic section-2 physical-model audit](../../supersonic/reports/documentation/MANUSCRIPT_AUDITS/SECTION_02_PHYSICAL_MODEL_AUDIT.md)
- [Subsonic methodology index](../../subsonic/reports/documentation/methodology/README.md)
- [Subsonic data distribution](../../subsonic/reports/documentation/methodology/DATA_DISTRIBUTION.md)

## Neural models, routing and evaluation

- [Supersonic training protocols](../../supersonic/reports/documentation/TRAINING_PROTOCOLS.md)
- [Supersonic neural-methodology audit](../../supersonic/reports/documentation/MANUSCRIPT_AUDITS/SECTION_04_NEURAL_METHODOLOGY_AUDIT.md)
- [Supersonic evaluation metrics](../../supersonic/reports/documentation/EVALUATION_METRICS.md)
- [Subsonic model registry](../../subsonic/atlas/models/MODEL_REGISTRY.csv)
- [Supersonic model registry](../../supersonic/provenance/manifests/MODEL_REGISTRY.csv)

## Scientific boundaries

The regimes use distinct base-state conventions, parameter supports, modal
representations, routing contracts, certification gates and historical
reference releases. The active documentation therefore keeps physical theory,
classical reference generation, neural inference, shooting initialization and
modal alignment separate. A sampled atlas does not certify a global stability
boundary, and documentary hashes do not constitute a fresh numerical replay.

## Reproducibility tiers

Use [`scripts/verify/verify_tiers.py`](../../scripts/verify/verify_tiers.py) to
list the pointer-safe metadata, bounded canary, result-table, figure, checkpoint,
archive and historical-execution tiers. The canary wrapper calls preserved
validators; it does not reimplement scientific tolerances.
