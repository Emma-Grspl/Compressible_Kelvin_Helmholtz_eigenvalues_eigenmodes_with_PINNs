# Final repository restructuring and publication handover

Status: **BLOCKED BEFORE COMMIT AND PUSH**  
Audit period: 2026-12-16 to 2026-12-17  
Branch: `main`  
Baseline commit: `f09a1777816f1794e92a536669b656f721cf5a31`

The structural migration, scientific preservation audit, checkpoint loading,
active figure collections, centralized asset materializer, and smoke tests are
implemented. The Git publication gate is intentionally closed because 93 active
SVG copies with legends still inherit typography below the mandatory 20 pt
contract. The files are scientifically validated historical PUBLICATION exports;
they were not edited at the XML or PDF level because that would risk clipping,
layout drift, and a false claim of regeneration.

No commit or push was performed after this critical style failure, in accordance
with the instruction not to publish a partially harmonized repository.

## 1. Repository organization

The implemented active architecture is documented in `REPOSITORY_STRUCTURE.md`.
It includes exactly three primary figure collections:

- `figures/{main,supplementary,article}` for cross-regime work;
- `subsonic/figures/{main,supplementary,article}`;
- `supersonic/figures/{main,supplementary,article}`.

These collections contain only README files and PDF/PNG/SVG graphics. The single
central integration hierarchy is `assets_article/`; the former `article_assets/`
tree is preserved byte-for-byte under
`documentation/historical_publication_releases/article_assets/`. The former
mixed regime figure trees are preserved under each regime's
`provenance/historical_figure_tree/`.

Active filenames use descriptive lowercase snake case. Historical identifiers
remain inside preserved releases when required by manifests, checkpoint loading,
or scientific traceability. The complete file-level mapping is
`old_to_new_path_mapping.csv`.

Major active and scientific directories now have English README files. Internal
directories of manifested or frozen releases were not modified. A repository-wide
one-README-per-directory requirement is not claimed complete for every historical
nested directory; adding files inside frozen releases would invalidate their
manifests. Their enclosing provenance README files document the exception.

## 2. Scientific preservation

The pre-restructuring baseline contains **61,792** files or preserved symlinks.
The relocation-aware exhaustive comparison reports:

| Check | Result |
|---|---:|
| Preserved at original path | 60,801 |
| Preserved at mapped path | 991 |
| Missing baseline entries | 0 |
| SHA-256 mismatches | 0 |
| Overall baseline preservation | **PASS** |

The baseline, current inventory, summaries, and mapping are stored in this
directory. The eight intentionally broken historical `/lustre/...` symlinks are
still present with identical link-target hashes; they are provenance and are not
required by active commands.

Checkpoint verification results:

- subsonic: 65/65 registered checkpoints loaded strictly on CPU, comprising 50
  canonical atlas experts and 15 retained P1/P2 models;
- supersonic: 17/17 canonical REFERENCE experts loaded strictly on CPU;
- subsonic deterministic inference canaries: 6/6 PASS (three P1/P2 and three P3);
- no training, optimization, shooting, or classical reference calculation was
  performed.

The strict-loading reports are under `validation/`. The subsonic validator's
overall status is `FAIL` only because its two embedded historical packaging test
trees are not portable in the unified layout: one assumes pre-migration paths,
and the other attempts to create scratch files inside a frozen release. These
failures are retained verbatim. Checkpoint loading, canaries, and scientific
count controls independently pass.

## 3. Figures and publication assets

The provenance registry contains **423 output rows**:

- 141 PDF;
- 141 SVG;
- 141 PNG.

They represent **47 distinct scientific figures**:

- 27 subsonic;
- 11 supersonic;
- 9 cross-regime.

Destination breakdown:

| Collection | Graphical files |
|---|---:|
| Root cross-regime figures | 54 |
| Subsonic figures | 162 |
| Supersonic figures | 66 |
| Central `assets_article` | 141 |

No new scientific figure or numerical result was invented. Validated title-free
release exports were materialized under descriptive names. PNG files were
genuinely rerasterized from the corresponding validated SVG vectors at 360 dpi;
they were not upsampled from the old 320 dpi raster files. PDF and SVG payloads
remain vector and byte-identical to their release sources.

Technical QA:

- complete PDF/PNG/SVG triplets: PASS;
- PNG resolution >= 360 dpi: PASS;
- PDF embedded-font markers: PASS;
- active figure directories contain only README files and graphical files: PASS;
- source and output SHA-256 registry: PASS;
- title-free status: inherited from and verified by each source PUBLICATION
  release contract;
- mandatory 20 pt legends: **FAIL for 93 SVG copies**;
- centralized palette and style module for future regeneration: implemented.

The exact failures are listed in
`validation/publication_graphics_audit.json`. The count includes duplicated active
and manuscript-integration copies; it does not mean 93 independent scientific
figures.

### Asset commands

```bash
python scripts/generate_assets.py --scope all --verify-only
python scripts/generate_assets.py --scope publication
python scripts/generate_assets.py --scope subsonic
python scripts/generate_assets.py --scope supersonic
python scripts/generate_assets.py --scope cross-regime
python scripts/generate_assets.py --scope supplementary
python scripts/generate_assets.py --figure complex_eigenmode_reconstruction
```

`rsvg-convert` and macOS `sips` are required only when rematerializing 360 dpi PNG
files. No dependency was installed during this task.

## 4. Reproducibility and tests

The root `test/` suite covers layout, allowed formats, style constants,
provenance hashes, output hashes, PNG resolution, checkpoint manifests,
strict-loading reports, relocation hashes, active absolute-path rules, and core
Markdown links.

Executed smoke command:

```bash
/Users/emma.grospellier/Documents/KH_ARTICLE_SUBSONIC/.venv/bin/python \
  -m pytest -m "not exhaustive" -q
```

Result: **11 passed, 2 deselected, 0 failed**. The only warning is that the
sandbox prevented pytest from creating its optional cache in the repository.

Executed exhaustive command:

```bash
/Users/emma.grospellier/Documents/KH_ARTICLE_SUBSONIC/.venv/bin/python \
  -m pytest -q
```

Result: **13 passed, 0 failed**. The relocation-aware SHA-256 inventory test is
therefore certified. This test success does not override the independent
publication-style gate, which remains failed because 93 active SVG copies use
legend typography below 20 pt.

## 5. Portability work

The active asset pipeline resolves paths from the repository root and contains no
personal absolute path. The subsonic local inference validator was updated to the
unified `atlas/`, `experiments/`, `evaluation/`, and `scripts/source/` paths. Its
pre-update source is preserved byte-for-byte in the restructuring evidence and
recorded in the old-to-new mapping.

Original plotting implementations are recorded per output in
`data/figure_sources/figure_provenance_registry.csv`. Several still encode the
pre-unification tree and hard-code typography and method colors. They are
preserved but are not advertised as portable active generators.

## 6. Git and Git LFS

- Branch: `main`.
- Remote: `origin` at the existing GitHub HTTPS URL.
- Baseline local and remote commit before restructuring: `f09a1777816f1794e92a536669b656f721cf5a31`.
- Existing tracked Git LFS objects: 10,754.
- `git lfs fsck`: PASS for the tracked baseline.
- Force push: not used.
- Commit created: **no**.
- Push attempted: **no**.

The repository remains intentionally dirty with the restructuring plus the
pre-existing user changes that were present at baseline. Nothing was reset or
discarded. New untracked scientific releases remain preserved in the working
tree; they were not staged after the critical QA failure.

## 7. Required closeout before publication

1. Create portable, non-mutating adapters for the original figure generators.
2. Regenerate each affected figure from its validated numerical inputs using the
   centralized style, mandatory semantic colors, and 20 pt legends.
3. Perform visual QA for clipping, margins, panel labels, colorbars, and legend
   overlap in PDF, SVG, and PNG.
4. Refresh the figure provenance registry and graphics audit; require a full PASS.
5. Rebuild the final post-restructuring inventory and rerun smoke plus exhaustive
   local tests.
6. Only then review the complete Git diff, stage intended changes, commit in
   logical units, push `main`, verify the remote commit, and verify all new Git LFS
   objects remotely.

Until these steps are complete, the repository must not be described as fully
publication-harmonized and no Git push success should be claimed.

## 8. Graphical regeneration update — 17 December 2026

The graphical closeout continued in
`documentation/publication/FINAL_GRAPHICAL_REGENERATION_REPORT.md`.

- All 31 affected unique figures were genuinely regenerated into a reviewed
  staging release from validated numerical sources or preserved plotting
  implementations.
- Six main manuscript compositions and one supplementary physical-loss
  ablation composition were produced in PDF, SVG, and 360 dpi PNG.
- `assets_article/` was reorganized by the actual manuscript structure and now
  contains 39 synchronized figure triplets (117 graphical files).
- Twelve affected cross-regime or supersonic figures were propagated to 72
  active exports.
- The refreshed global audit passes PNG resolution and PDF font embedding but
  retains 38 legend failures, exactly the two active copies of 19 protected
  subsonic figures. Their reviewed staged and manuscript-asset copies pass.
- The preservation inventory was refreshed: all 61,792 baseline records remain
  present with zero missing artifacts and zero SHA-256 discrepancy.

No graphical failure was excluded from the audit. Final publication status
remains blocked until explicit authorization permits synchronization of the
protected `subsonic/figures` destinations.
