# KH editorial figures V2.1 — targeted non-destructive overlay

This **targeted V2.1 correction** contains only regenerated CF03, CF05A and CF05B, with their SVG/PDF/PNG exports, captions, reproducible Matplotlib script, frozen V2 input tables and validation evidence. It is not a replacement for the complete V2 release.

## Scientific changes

- **CF03:** direct PINN goes directly to TEST-reference scientific scoring, **without** the classical shooting/root+modal numerical-certification block. The independent random branch remains routing-independent. The PINN-seeded branch only transfers a neural eigenvalue to the classical solver. Regime-specific frozen expert selection is explicit.
- **CF05A:** subsonic results are grouped by N680/N720/N800, with three neural seeds per budget (no falsely continuous nine-configuration curve); individual direct/seeded results and descriptive direct means are shown. Supersonic results show three nearest-anchor realizations, recomposed from frozen T06 and S10.
- **CF05B:** top panels show six-permutation joint-success percentages for each maximum start budget; lower panels show the measured *mean number of starts used*, not CPU time. No annotations overlap the axis ticks.

## Data and scope

Numbers are taken only from the four bundled frozen V2 CSV tables:
`T05_SUBSONIC_RESULTS.csv`, `T06_SUPERSONIC_RESULTS.csv`, `S10_PAIRED_TRANSITIONS.csv`, `RANDOM_MULTISTART.csv`.
The script asserts the frozen pooled counts and the six-permutation budget-3 subsonic values before creating the figures. It does **not** read the original pointwise datasets and does not constitute a new independent scientific rerun.

## Regeneration

From this directory:

```bash
python3 FIGURE_SOURCES/scripts/build_kh_v21.py
shasum -a 256 -c SHA256SUMS
```

The second command verifies the delivered archive, and should be run **before** regeneration (regeneration may change PDF metadata). Required: Python 3, matplotlib, numpy. No model or solver code is imported.

## Integration on Mac

From the unpacked distribution directory run `bash INSTALL_ON_MAC.sh` to install this patch as a new sibling of V2 under `~/Documents/ARTICLE_KH/article_assets/releases/`. The installer verifies V2 CSV inputs and package SHA-256 and refuses to overwrite an existing destination.

CF01, CF02, CF04 and all twelve tables remain in the intact V2 release. Their data and figures are **not changed**. The computational timing benchmark remains `NOT_CLOSED`.
