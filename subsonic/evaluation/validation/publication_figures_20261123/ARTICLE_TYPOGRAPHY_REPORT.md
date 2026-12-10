# Article typography and export report

## Result

`PASS` for the nine provisional full-width article candidates. This is a technical validation, not author approval and not journal compliance. The journal state is `JOURNAL_TEMPLATE_PENDING`.

## Provisional export profile

- Width target: 7.2 inches, full-width/two-column candidate.
- Main title: removed; panel labels retained.
- PNG: 360 dpi (12/12 article and revision PNG exports verified at 360 dpi).
- Dominant PDF text sizes: 11 pt ticks/annotations, 12 pt legends/panel titles, 13 pt axis labels. Smaller character boxes reported by PDF extraction are mathematical superscripts/subscripts or marker glyphs, not independently specified body text.
- PDF and SVG remain vector outputs with extractable text.
- One-column export was intentionally refused because the selected multi-panel layouts do not meet the requested final text sizes at 3.5 inches.

Detailed measurements are in `PDF_TYPOGRAPHY_AUDIT.csv` and `PNG_EXPORT_AUDIT.csv`.

## Visual review

- `GEN-01`: converted to a three-row article layout; scientific blocks preserved; final journal proof still required because it is annotation-dense.
- `P0-01`: clean at provisional full width.
- `P1-01`: compact English legends; clean at provisional full width.
- `P2-01`: shared legend; clean at provisional full width.
- `P3-04`: shared legend; clean at provisional full width.
- `P3-01`: combined atlas/failure legend and compact colorbars remove prior collisions.
- `P3-02`: shared legend and adjusted spacing; clean at provisional full width.
- `P4-01`: legacy title-free layout is technically clean, but its targeted scientific revision should be chosen before manuscript locking.
- `P4-04`: legacy title-free layout is technically clean, but the new percentage-based candidate should be chosen before manuscript locking.

## Supplementary figures explicitly audited

- `P0-03`: not approved for manuscript use. Its log display converts exact spectral zeros into a floating-point floor near `1e-307`; the corrected P0-05 candidate explicitly handles zeros.
- `P1-06`: scientifically source-backed but too dense for a reliable one-column proof without the journal dimensions; retained as supplementary and marked `NEEDS_TEMPLATE_PROOF`.
- `P2-02`: heatmap/colorbar layout is scientifically source-backed but needs a final-size journal proof; retained as supplementary and marked `NEEDS_TEMPLATE_PROOF`.

## Integrity

All nine article scientific artist fingerprints are unchanged before and after title/layout adaptation. The source canonical hashes were checked before and after generation. All 27 article exports match `figures/article/audit/ARTICLE_FIGURE_MANIFEST.csv`.
