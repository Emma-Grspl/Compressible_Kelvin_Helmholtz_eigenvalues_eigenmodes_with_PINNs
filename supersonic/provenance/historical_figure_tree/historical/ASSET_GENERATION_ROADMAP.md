# Asset generation roadmap

## Gate 0 — catalogue approval (completed in principle)

- Review and approve the panel composition in MAIN_ARTICLE_FIGURES.md, table schema, and 18 supplementary families.
- Confirm the three frozen F04 target rules and the decision to omit a stability boundary.
- The catalogue principle is approved. Production remains individually gated asset by asset.

## Gate 1 — evidence and style freeze (completed for produced assets)

- Hash every source listed in ASSET_REGISTRY.csv.
- Generate a read-only validation report for row counts, unique keys, 246 unique anchors, 358 local allocations, S5/S8/joint totals, six shooting configurations, and 38 uncertified modes.
- Freeze style tokens from the subsonic visual grammar without writing to the subsonic repository.
- Freeze captions, units, log/zero handling, method colors, and denominators.
- Use `FIGURE_STYLE.json` as the single machine-readable style source and `FIGURE_STYLE_GUIDE.md` as its audited documentation.

## Gate 2 — resolve the sole missing scientific input

- After explicit authorization, implement a minimal inference-only F04 exporter for targets 667, 48, and 6 exactly as specified in F04_INFERENCE_EXPORT_SPEC.md.
- Verify checkpoint and reference-mode hashes before loading; disable gradients; do not train, optimize, shoot, benchmark, or alter sources.
- Export immutable NPZ/JSON bundles plus hashes; independently recompute the already published scalar S8 metrics and require agreement before accepting the arrays.
- If this gate is not authorized, F04 remains a metrics-only placeholder and is not publication-ready.

## Gate 3 — plot-ready extraction

- Build one read-only extractor per asset family; outputs only under `09_ARTICLE_ASSETS/FIGURES/` or `09_ARTICLE_ASSETS/TABLES/`.
- F01: use exact FIX1 sample coordinates, omit interpolation, support hull, and neutral boundary.
- F02: render training domains and router assignment as separate layers.
- F06/T03: combine spectral and definitive modal evidence under the shooting join rule.
- Every extraction emits a data file and audit manifest before any drawing.

## Gate 4 — figure-by-figure production

Produce assets only after individual approval, in the provisional order F01, F02, F03, F04, F05, F06, F07, then tables and supplements. For each asset:

1. one script generates `REPOSITORY` and `PUBLICATION` from the same hashed intermediate data;
2. export each version as vector PDF, SVG, and 320 dpi PNG;
3. validate counts, units, scales, hashes, embedded PDF fonts, SVG text, PNG density, labels, clipping, margins, and caption claims;
4. create a dual-version preview sheet;
5. conduct scientific and visual review;
6. revise without changing source evidence;
7. mark author approval explicitly.

The current Section 3 authorization has advanced `F02`, `F03`, `F05`, `F06`, `F07`, `T01`–`T03`, `S01`, `S01B`, and `S01C` through technical and visual QA. They await editorial review. F01 remains unchanged. F04 is stopped at Gate 2 because neural modal fields are absent and inference is not authorized. Unregistered supplementary families remain `NOT_STARTED`.

**Current checkpoint:** main and supplementary preview boards are available under `PREVIEWS/`; author review is required before manuscript integration. No asset has entered Gate 5.

## Gate 5 — manuscript integration

- Copy only author-approved exports to 10_MANUSCRIPT.
- Record final hashes, dimensions, typography checks, and source manifests.
- Re-proof at the journal’s final one-/two-column dimensions; the current 7.2-inch profile is provisional.
- Keep rejected and superseded candidates outside the manuscript tree with their audit trail.

## Stop conditions

Stop generation if a hash changes, a row/pass total disagrees, a field is inferred from the wrong report, a log axis silently floors zero, a router region is confused with a training domain, a PINN_02 inherited field is presented as active, or an uncertified modal reconstruction is counted as a failure.
