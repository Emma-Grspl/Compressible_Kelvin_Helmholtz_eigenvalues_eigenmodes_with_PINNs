# Final publication closeout report

## Scope and status

The requested graphical and repository closeout is complete for the active
publication scope. No training, inference, shooting, classical reconstruction,
benchmark, dependency installation, or scientific rescoring was performed.
Only frozen tables, archived validated SVGs, publication composition, and
documentation were used.

## Corrected figures

Four figures that represented superseded populations were regenerated from
their canonical pointwise tables:

| Active figure | Verified population | Result |
|---|---|---|
| `subsonic_method_success_and_spectral_error` | direct 17,878/18,000; PINN-seeded 17,991/18,000; random 4,580/6,000 | corrected |
| `subsonic_acceptance_rescoring_transitions` | both 17,878; direct-only 0; seeded-only 113; neither 9 | corrected |
| `supersonic_spectral_prediction_accuracy` | REFERENCE: 1,880 spectral, 1,991 modal, 1,879 joint out of 2,000 | corrected |
| `supersonic_robustness_and_local_failure_structure` | joint 1,879, 1,837, 1,886; 1,765 common successes; 69 common failures | corrected |

The generator is
`scripts/figure_generation/regenerate_critical_figures_svg.py`. The source and
output hashes are recorded in
`data/figure_sources/critical_figure_corrections_manifest.json`. It creates SVG,
vector PDF, and true 360 dpi PNG exports without a plotting-library installation.
The 24 affected registry rows and all 12 central publication copies were
verified against their recorded SHA-256 values.

The incompatible older exports remain traceable in the preserved subsonic and
supersonic historical figure trees. They are no longer the active copies.

## Complex eigenmode reconstruction

`complex_eigenmode_reconstruction` is now a reproducible twelve-panel
composition with unique labels (a)--(l). It preserves pressure and transverse
velocity for the three subsonic representations, pressure and physical
pressure derivative for the three supersonic cases, and the archived difficult
case with derivative overlap 0.6521129. Internal target identifiers are not
displayed. A single pressure-derived complex alignment is retained for both
fields in each case; no unit-maximum display normalization is asserted.

Generator and manifest:

- `scripts/figure_generation/compose_complex_eigenmode_publication.py`;
- `data/figure_sources/complex_eigenmode_composition_manifest.json`.

All three formats are synchronized between `figures/article/` and the central
Section 5 asset directory. The PNG is 360 dpi and 2,700 pixels wide.

## Manuscript integration and diagnostic definitions

The supplied manuscript contains exactly seven main and twenty Supplementary
PNG figure calls. The complete mapping is
`data/figure_sources/manuscript_figure_mapping.csv`; every canonical source path
exists. `ARTICLE_FIGURE_INTEGRATION_GUIDE.md` and
`MANUSCRIPT_INTEGRATION_PATCH.tex` provide the required path and caption
changes without rewriting the manuscript.

`ACTIVE_FIGURE_DEFINITIONS.md` records the recovered definitions, including:

- representative classical mode `T2000_0000` and its exact coordinates;
- the Riccati `e_gamma` norm and the meaning of “Core q error”;
- the six-nearest-neighbour graph and exact pressure shape distance
  `sqrt(1 - overlap^2)`;
- the artificial IEEE logarithmic display floor;
- the epoch-10,000 scope of frozen physical-residual diagnostics;
- the separate timing populations, including 8,928 certified modes versus
  8,966 attempted reconstructions.

All 27 manuscript paths and extensions were checked. A local full LaTeX run was
started against the supplied source and successfully resolved graphics through
page 56, including the formerly missing continuity figure, but was stopped
because raster decoding was disproportionately slow. It is not claimed as a
completed compilation PASS; path completeness is established independently by
the 27-row mapping check.

## Documentation and licensing

Navigation README files cover the repository root, documentation, data,
scripts, tests, both regimes, model registries, validation records, figures,
and publication assets.

No licence file was found in the repository or reachable history. No rights
holder, year, institutional authorization, or co-author approval is recorded.
`LICENSING_PROPOSAL.md` proposes a concrete code/documentation/data split but
does not apply a licence. The public repository therefore remains unlicensed
until the rights holders make that decision. Third-party material is not
relicensed.

## Newly executed checks

- canonical source counts recomputed by direct CSV reading: PASS;
- corrected registry hashes: 24/24 PASS;
- central corrected-copy hashes: 12/12 PASS;
- complex composition manifest: PASS;
- corrected PNG resolution: five active publication PNGs at 360 dpi;
- manuscript mapping: 7 main + 20 Supplementary, 27/27 sources present;
- Python syntax parsing for the three affected generators: PASS;
- clean Python 3.11 CPU installation: PASS;
- frozen subsonic and supersonic inference canaries: PASS;
- non-exhaustive repository suite: 12 passed, 2 exhaustive tests deselected.

The active vector conversion is centralized in
`scripts/figure_generation/vector_export.py`. It uses `rsvg-convert` for true
rasterization and writes the standard PNG physical-resolution chunk directly;
the previous mandatory macOS `sips` dependency has been removed. This path was
tested with librsvg 2.61.3 on macOS/arm64. Linux/conda use is supported by the
design and installation hints but was not executed in this closeout.

The 61,000-plus-file inventory and strict loading of all checkpoints were not
rerun because no scientific binary was modified. Earlier exhaustive evidence
is retained in `documentation/repository_restructuring/validation/` and is not
misrepresented here as a new run.

## Reproducible commands

```bash
python3 -B scripts/figure_generation/regenerate_critical_figures_svg.py \
  --output /private/tmp/kh_critical_fast --synchronize
python3 -B scripts/figure_generation/compose_complex_eigenmode_publication.py
python -m pip install -r requirements/cpu-canary-py311.txt
python scripts/verify/run_cpu_canaries.py --regime all
python -m pytest -p no:cacheprovider -m "not exhaustive" -q
```

## Git publication

The closeout targets branch `main` and the existing `origin` remote. Commit and
remote verification identifiers are reported in the final task handoff after
the authorized push. No force push is used.

GitHub rejected the first publication attempt because one provenance archive
(`KH_SUB_P4_PROVENANCE_20261212_V1.tar`, 5,255,772,160 bytes) exceeds the
platform's hard 2 GiB limit for a single Git LFS object. The unpublished local
closeout commit was therefore amended only to change this archive's transport
representation. The original remains intact locally and is stored remotely as
three ordered LFS chunks of 1,992,294,400, 1,992,294,400, and 1,271,183,360
bytes. Concatenation was verified to reproduce the original SHA-256 exactly:
`b30841cb6a9549502c58192366b32837f0b9a85f00da2b5354644eb040f8a874`.
The chunk hashes and reconstruction command are recorded in the adjacent
`KH_SUB_P4_PROVENANCE_20261212_V1.tar.parts/README.md` file. No scientific
payload was altered or omitted.
