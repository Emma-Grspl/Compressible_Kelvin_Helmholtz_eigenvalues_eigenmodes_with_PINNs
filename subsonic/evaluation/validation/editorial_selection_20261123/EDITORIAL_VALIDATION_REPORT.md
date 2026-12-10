# Editorial selection and README integration report

Date: 2026-11-23

Overall status: **PASS WITH HUMAN REVIEW REQUIRED**

No scientific figure, checkpoint, sealed TEST file, classical reference, frozen metric, historical manifest, or classification was modified. No title-free figure was produced. No commit or push was created.

## Deliverables

- `manuscript/FIGURE_SELECTION_PROPOSAL.md`
- `manuscript/FIGURE_SELECTION.csv`
- `manuscript/FIGURE_REVIEW_INDEX.md`
- `manuscript/figure_review_index/contact_sheet_01.png` through `contact_sheet_05.png`
- `manuscript/VISUAL_CORRECTION_REGISTER.md`
- updated `README.md`
- `validation/readme_markdown_paths_20261123/README_MARKDOWN_PATH_VALIDATION.md`
- `validation/readme_markdown_paths_20261123/README_MARKDOWN_PATH_VALIDATION.json`

The selection CSV contains all 50 catalogue entries: 9 MAIN, 23 SUPPLEMENTARY, 6 SHOWCASE_ONLY, and 12 NEEDS_REVIEW. Thirty-seven entries resolve to a present canonical file or directory; 13 planned or blocked paths currently have no output.

## Visual audit

All 25 available canonical scientific PDFs were rasterized and inspected. Five validated showcase compositions were also inspected at original resolution.

Review classifications across the full 50-entry catalogue:

- 31 ACCEPTED_FOR_REVIEW
- 7 NEEDS_VISUAL_REVISION
- 6 NEEDS_SCIENTIFIC_REVIEW
- 6 BLOCKED for visual review because no canonical output is present

The six visually blocked entries include only two catalogue-level scientific blockers (P0-07 and P4-07). The remaining four are planned/READY concepts without a canonical file and are not reclassified as scientific failures.

No clipping, corrupted glyphs, or non-English visible labels were found in the 25 PDFs. GEN-01, P0-03, P1-06, P2-02, P3-01, P3-02, and P4-01 require a final-size proof because their annotation density is high. No figure was regenerated.

## README integration

The README now covers the physical problem, scientific objectives, P0-P4 progression, PINN and atlas methodology, validated results, isolated installation, reproducible validation commands, repository organization, reference-data conventions, and documented limitations.

Four existing validated showcase PNGs are embedded using repository-relative paths:

- repository banner;
- P0-P4 workflow;
- P3 routing explainer;
- validated-results summary.

The README preserves the frozen results:

- P3: 1,984/2,000 historical joint successes (99.2%);
- direct PINN: 17,878/18,000 joint successes;
- PINN-seeded shooting: 17,978/18,000 joint successes;
- random shooting: 5,363/6,000 joint successes;
- P4: 42,000 evaluations, 834 promotions, and 21 configurations.

It explicitly separates robust spectral success from joint spectral/modal success and makes no cost-accuracy or unestablished modal-uncertainty claim.

## Markdown-path validation

`scripts/verify/validate_readme_links.py` checked 13 local Markdown targets. Result: **PASS**, 13/13 present, repository-relative, and inside the repository. All four images come from `assets/showcase/`; no missing scientific visual was replaced.

## Non-regression

- `scripts/verify/verify_repository.py`: **PASS**.
- Full frozen-file SHA256 comparison against `reproducibility/FILE_MANIFEST_SHA256.csv`: **PASS**, 25,561/25,561 files checked, zero failures.
- `.venv/bin/python scripts/verify/verify_final_assets.py`: **PASS**.
- Core asset manifest: 34/34 entries matched size and SHA256.
- Final scientific asset manifest: 58/58 entries matched size and SHA256.
- Showcase asset manifest: 14/14 entries matched size and SHA256.
- Frozen cardinalities: 720 classical TRAIN, 2,000 classical TEST, 5 P1 checkpoints, 10 P2 checkpoints, and 50 P3 joint checkpoints: **PASS**.
- Frozen scientific controls: P3 1,984/2,000; P4 42,000 rows, 834 promotions, and 21 configurations: **PASS**.

The asset verifier initially invoked with the base Python interpreter could not import pandas. It was rerun in the existing repository `.venv` without installing anything and passed. This was an environment-selection issue, not a scientific or asset failure.

## Remaining human decisions

- approve or revise the nine proposed main figures;
- decide whether P3 routing should remain separate or be consolidated with P3 coverage/results;
- select the target journal dimensions before typography changes;
- authorize the later title-free exports;
- resolve the missing-source and timing-protocol blockers before considering P0-07 or P4-07;
- provide license and author metadata before public release.

`ACCEPTED_FOR_REVIEW` is a technical classification only and does not assert author approval.
