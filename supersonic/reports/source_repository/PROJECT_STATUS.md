# Project status and hand-off

## Current state

The transferred supersonic repository has been inventoried and documented without changing historical scientific artefacts. The companion `KH_ARTICLE_SUBSONIC` repository was read only and used for editorial conventions, asset taxonomy, and reproducibility patterns.

Confirmed: 51 selected checkpoints; 34 seed-initialization checkpoints; 2,000 unique FIX1 coordinates; 2,000 native mode arrays reported by the classical final report; exact FIX1 CSV SHA-256; 358 complete anchor allocations per atlas; final direct, robustness, shooting, modal, and timing counts; one valid internal reference symlink; no case-folding collision; no missing target among the 3,790 exact portable mappings.

The Section 3 classical-reference audit is complete. Main figures F02–F07; main tables T01–T03; and supplementary assets S01, S01B, and S01C have been generated and passed technical plus visual QA. They remain subject to editorial approval. F01 was not modified or regenerated during the F04 step.

The neural-methodology and supersonic-results audits are complete. They include a 2,499-row source-hashed statistics table and a claims register. Supplementary tables S02A–S02D were generated as CSV and LaTeX from frozen registry/result files only. F04 was completed by the explicitly authorized inference-only evaluation of the three predeclared targets 667, 48, and 6. Archived eigenvalues and S8 metrics were reproduced within historical tolerances before any figure was drawn; no training, optimization, shooting, new classical calculation, or benchmark was run.

## Validated versus limited

- **Data integrity:** verified for the canonical FIX1 CSV, all 51 selected checkpoint paths/hashes recorded by their pipelines, and all 1,074 anchor-mode references used by the 51 configurations.
- **Existing-result exploitability:** high. Final pointwise CSVs, reports, roots, modal scores, and timing exports are present.
- **Documentary reproducibility:** established through the new inventory, registries, source maps, and documentation.
- **Script portability:** partial. Exact path mappings exist, but many frozen scripts retain `/lustre` or `/linkhome` paths and do not call `portable_paths.py`.
- **Inference reproducibility:** verified locally for the narrowly scoped F04 targets only, using existing Python 3.10 / PyTorch 2.10 dependencies with no installation. This does not certify full-atlas replay or training reproducibility.
- **Classical replay:** Jean Zay replay evidence is present, but the standalone runtime is explicitly uncertified and macOS replay was not run.
- **Training reproducibility:** not claimed. Historical environments are not locked, and PINN_02/PINN_16 use an approved standard schedule because their exact historical schedules were not recovered.

## Main scientific cautions

1. `REFERENCE` is development-selected; do not treat all three atlases as IID replicates.
2. REF2000 participated in development and selection; do not call it untouched.
3. Root convergence is not physical success. Use S5, modal certification/S8, and joint status separately.
4. Thirty-eight shooting modal reconstructions are uncertified and remain excluded from modal/joint successes.
5. Multi-start results are retrospective permutations of three existing random campaigns, not six new independent experiments.
6. Timing comparisons must state warm/preloaded routing and included components.

## Outstanding actions

- Confirm whether public release needs a license, authorship metadata, DOI, and a reconstructed environment file.
- Decide whether to certify a portable macOS inference/replay environment; this requires explicit authorization before any dependency installation or model execution.
- Resolve the mismatch between `BENCHMARK_DESIGN.json` placeholder text and the recovered pinned runner, which does contain the random distribution and solver parameters.
- Review the produced publication preview boards and approve or request editorial changes to F02–F07, T01–T03, and S01/S01B/S01C.
- Decide whether to supply the missing provenance-complete digitized Blumen contour CSVs; without them, only the qualified local comparison can be shown.
- Do not deduplicate the 85 historical checkpoint copies or restructure runtime directories without a separate approved migration plan.

## Entry points

- Repository audit: `06_MANIFESTS/REPOSITORY_AUDIT.md`
- Dependencies/portability: `06_MANIFESTS/DEPENDENCY_AUDIT.md`, `06_MANIFESTS/PORTABILITY_REPORT.md`
- Scientific evidence: `06_MANIFESTS/SCIENTIFIC_DATA_AUDIT.md`
- Models: `06_MANIFESTS/MODEL_REGISTRY.csv`
- Article planning: `09_ARTICLE_ASSETS/ASSET_MASTER_PLAN.md`
- Section 3 audit: `DOCUMENTATION/MANUSCRIPT_AUDITS/SECTION_03_CLASSICAL_REFERENCE_AUDIT.md`
- Neural methodology audit: `DOCUMENTATION/MANUSCRIPT_AUDITS/SECTION_04_NEURAL_METHODOLOGY_AUDIT.md`
- Supersonic results audit: `DOCUMENTATION/MANUSCRIPT_AUDITS/SUPERSONIC_RESULTS_AUDIT.md`
- Source-hashed result statistics: `DOCUMENTATION/MANUSCRIPT_AUDITS/SUPERSONIC_RESULTS_STATISTICS.csv`
- Scientific claims register: `DOCUMENTATION/MANUSCRIPT_AUDITS/SUPERSONIC_SCIENTIFIC_CLAIMS.md`
- Asset production report: `09_ARTICLE_ASSETS/ASSET_PRODUCTION_REPORT.md`
- F04 inference and reproduction report: `09_ARTICLE_ASSETS/FIGURES/F04/F04_INFERENCE_AND_REPRODUCTION_REPORT.md`
- Proposed organization: `DOCUMENTATION/REPOSITORY_ORGANIZATION_PROPOSAL.md`

The repository root is not currently a Git repository. This hand-off therefore describes files on disk rather than a committed revision.
