# C50/N720 — fixed spectral/modal anchor coordinates and independent TEST2000

## What is locked
- **Exactly 720 distinct global (Mach,eta) training coordinates**; these same coordinate IDs are used for both spectral and modal references. The 50 charts may share anchor IDs where their rectangles overlap: **duplicates across experts do not create new global points**.
- **Exactly 2000 distinct and off-anchor TEST coordinates**, disjoint also from the previous 2048-point historical holdout when that file is provided.
- In Mach–eta, both sets span the historic atlas's 0.02–0.98 domain. The frozen 50 chart rectangles are in CHART_USAGE_50.csv.
- 320 anchors space-fill the full domain, plus 8 anchors seeded inside each of the 50 historic charts (400). This deliberately increases density per unit area in smaller, specialist charts. This is a transparent **geometric proxy**, not a proof that a location has larger physical error.
- TEST: 1500 globally distributed points + 10 per chart (500). Preserve `stratum`: these are not an area-uniform 2000-point sample; **never report the raw percentage as an area-uniform estimate**. Report the global and chart-stratified results separately or use prespecified sampling weights.

## NOT YET A READY-TO-TRAIN REFERENCE DATASET
The `ci_reference` and `modal_reference_file` cells in ANCHORS_720...csv are deliberately empty. To create actual spectral **and** modal anchors, compute **independent classical eigenvalues and eigenmodes at all 720 coordinates**, with a fixed branch, gauge/phase, and y-grid convention; validate every result. Modal eigenfunctions require arrays (e.g. validated NPZs) rather than just a scalar CSV. Mark failed solver points as missing; do not silently replace by interpolation or add coordinates.

The TEST2000 file has coordinates only. Its independent classical labels should be computed in a sealed evaluation workflow, not exposed to any training, anchor selection, or hyperparameter adjustment. The 2000 test labels must NEVER be used as 2000 more training anchors.

## Training and fairness rules
1. Use **the final-stage training methodology of the 48 historical standard charts for all 50**, including N3_LOW and N3_HIGH, with the primary-stage training reconstructed separately from random initialization. No N3-only Gamma/field-freezing special refinement unless explicitly approved as a different experiment.
2. Every source of **classically supervised scalar eigenvalues or eigenfunctions** must be restricted to the 720 anchor IDs. No historical additional local spectral grids, modal banks outside this list, N3 dense additions, or implicit supervised additional points.
3. Ordinary physics collocation and boundary sampling are NOT labeled spectral/modal anchors; record them separately and keep the collocation protocol fixed across ablations.
4. Fail closed if any model requests a classically supervised coordinate not in ANCHORS_720...csv, or if spectral/modal reference data are incomplete or unverified. Do not launch full training until the label generation and audit are finished.
5. Copy the two CSVs and MANIFEST unchanged into the eventual frozen experiment. Do not regenerate TEST to improve results and do not use the sealed TEST to tune the model.

## Explicit limitations
The existing historical numerical reference 2021/2048 was obtained using other local anchor coordinates and N3-specific treatment. This new C50/N720 experiment may have different accuracy; no 98% result is guaranteed. The chart-based density allocation is a deliberate new design that needs scientific validation independently of the held-out TEST.
