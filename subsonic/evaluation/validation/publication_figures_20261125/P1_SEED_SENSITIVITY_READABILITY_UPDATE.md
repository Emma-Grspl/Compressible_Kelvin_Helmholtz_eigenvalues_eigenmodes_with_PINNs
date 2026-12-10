# P1 seed-sensitivity readability update

Date: 2026-11-25

## Scope

Only the presentation of `p1_seed_sensitivity` was changed. The figure still reads the same three frozen source tables and plots the same five seeds, retained spectral predictions, classical reference, closest recorded trajectory errors, and retained-model errors. No training, shooting calculation, checkpoint evaluation, or scientific-data rewrite was performed.

## Graphical changes

- Moved both legends below their respective panels; no legend remains inside a plotting area.
- Increased axis-label, tick, panel-title, and legend sizes for manuscript readability.
- Shortened the English panel titles and axis labels.
- Preserved the project palette: classical reference in black and PINN quantities in pink.
- Increased the bottom margin and inter-panel spacing so legends and labels remain fully inside the canvas.
- Generated the repository variant with its title and the article variant from the same builder without a main title.
- Exported both variants as PDF, SVG, and 360-dpi PNG.

## Frozen-source verification

The source SHA256 values still match the frozen manifests:

| Source | SHA256 | Status |
|---|---|---|
| `results/p1/fixed_M_alpha_snapshot/frozen_campaign/analysis/P1_FROZEN_2026-09-24_trajectory.csv` | `6d339b9e832ecf6d4ad242ec6dd070d10f56cda17192acdd008e245bfff5d4cb` | PASS |
| `results/p1/fixed_M_alpha_snapshot/frozen_campaign/analysis/p1_eigenpair_audit_10k_all_seeds.csv` | `e330b66653e0e3bdf93550acb1efadd70a07edbbc3e2a4c8398b0fd3293e81d9` | PASS |
| `results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv` | `13deb70daff59896b53d8cf3ad9cbdb1ecc3791f0e4074635fdbca6d4064b4c5` | PASS |

## Output verification

| Variant | PDF | SVG | PNG | Visual QA |
|---|---|---|---|---|
| Repository, with title | PASS | PASS | PASS, 360 dpi | PASS |
| Article, without title | PASS | PASS | PASS, 360 dpi | PASS |

The plotted line and collection coordinates were compared programmatically between the two variants and are exactly identical. Both PNG files were opened and inspected. Both PDFs were rendered through Poppler and inspected against the PNGs. No legend or text overlaps the data or axes, no text is clipped, both legends are fully visible below the panels, and the article variant contains no main title.

## Final export checksums

| File | SHA256 |
|---|---|
| `figures/main/p1_seed_sensitivity.pdf` | `7cf90c55a8b219076e83aa0641215beba90d9f722615f16f0bba80f52c367490` |
| `figures/main/p1_seed_sensitivity.svg` | `575f2506a344075b77412baa3c2a0f71cda8843d19b02702383949fa77dd7958` |
| `figures/main/p1_seed_sensitivity.png` | `a9633111e299de3f9d6444f919ad5a6cd3245e5aad229e90473246493552aa87` |
| `figures/article/p1_seed_sensitivity_article.pdf` | `0e3745b5553fdbedcd73a65becb0d87c473a70ff9b5245c571649d6b626e455e` |
| `figures/article/p1_seed_sensitivity_article.svg` | `5e47342c4b641763aae2b3ee47e98e39bb000c06640d136ba4e92bfd488351f5` |
| `figures/article/p1_seed_sensitivity_article.png` | `45bc6f5711ea48cd8bb027dc95241c91973030786f3a48044207f5ac2b118f82` |

No commit was created.
