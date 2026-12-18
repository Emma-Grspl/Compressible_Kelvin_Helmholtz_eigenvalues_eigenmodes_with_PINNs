# Asset validation report

Status: **PASS** for every non-timing figure; **PASS WITH DECLARED SCOPE LIMITATION** for SF01.

- Canonical pointwise recount assertions passed.
- Six PDFs are single-page vector outputs and Poppler rendering succeeded.
- All PDF font resources are embedded; SVG exports retain live text.
- Every PNG is 2,304 pixels wide, exactly 7.2 inches at 320 dpi.
- The Poppler contact sheet was visually inspected: panel labels, axes and annotations are legible, with no clipping or title-shaped blank band.
- SVG requests DejaVu Sans. The local librsvg PDF backend labels its embedded subset face as Helvetica; this is recorded rather than hidden and no dependency was installed.
- SF01 presents independent timing scopes and cannot be used for a cross-regime speedup.
