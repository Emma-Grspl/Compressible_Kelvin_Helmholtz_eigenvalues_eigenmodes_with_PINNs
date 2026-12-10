# Main article tables

## Production status

`T01`, `T02`, and `T03` are `PRODUCED_REQUIRES_EDITORIAL_REVIEW`. Each directory under `TABLES/` contains a CSV, a booktabs-compatible LaTeX `tabular`, a separate English caption, and a provenance/validation manifest. The tables were generated from the same frozen inputs as the corresponding figures and were not inserted into the manuscript.

## Shared production contract

Every table must have a machine-readable CSV and a LaTeX `tabular` export generated from the same intermediate rows. The manuscript caption is stored in a separate English caption file, not embedded in the tabular content. Source paths and SHA-256 hashes, transformations, units, denominators, and validation checks belong in the table manifest.

## T01 — Atlas configuration and classical supervision budget

**Rows:** PINN_01–PINN_17, with a final total row. **Columns:** parent; training-domain limits; selected candidate; active modal representation; spectral/modal widths and depths; number of modal experts/frequencies; unique-anchor contribution; local spectral/modal allocations; checkpoint hash prefix. Sources: 06_MANIFESTS/MODEL_REGISTRY.csv, 02_PIPELINES/REFERENCE/*/resolved_config.json, and TRAINING_PIPELINE.json.

Transformations: report 246 de-duplicated (Mach, alpha) coordinates separately from 358 expert-local allocations; never sum repeated allocations as new classical solutions. All coordinates are dimensionless. PINN_02 receives a footnote identifying p_scaled direct pressure/gradient outputs and excluding inherited inactive Riccati/gate fields. Graphic convention: grouped rows by domain family, REFERENCE only. Limit: architecture values describe the selected atlas contracts, not uncertainty across seeds.

**Provisional legend:** “Configuration of the 17 local experts and complete classical spectral/modal supervision budget. Unique classical coordinates and repeated local allocations are counted separately.”

## T02 — Direct spectral, modal, and joint accuracy across atlas realizations

**Rows:** REFERENCE, SEED_2345, SEED_3456; optional final “descriptive pooled” row visually separated. **Columns:** n=2000; S5 pass count/percent; S8 pass count/percent; joint count/percent; spectral-only failures; modal-only failures; both failures; checkpoint-set label.

Sources: 04_RESULTS/SUMMARY.json validated against 04_RESULTS/{REFERENCE,SEED_2345,SEED_3456}/POINTWISE_FIX1_2000.csv; columns s5_pass, modal_pass, joint_pass, joint_category. Transformations: integer sums and percentages using 2,000 as each atlas denominator. Units: count and percent. Convention: REFERENCE row shaded and explicitly labelled development-selected; new seeds unshaded. Limit: no standard errors or inferential confidence intervals; three atlases are not IID replicates.

**Provisional legend:** “Direct spectral (S5), modal (S8), and joint performance under fixed routing. REFERENCE was selected during development; the other two rows are newly trained realizations.”

## T03 — Comparative method performance and computational cost

**Rows:** direct REFERENCE/2345/3456; PINN-seeded shooting REFERENCE/2345/3456; random shooting seeds 11939/24471/39077; retrospective random multi-start budgets 2 and 3 summarized as a range across orders where space permits. **Columns:** attempts/targets; numerical roots; S5; S8 certified pass; uncertified modal reconstructions; joint success; median/P95 latency; aggregate compute; compute per joint success.

Sources: direct 04_RESULTS/*/POINTWISE_FIX1_2000.csv and 07_SHOOTING_BENCHMARK/DIRECT_TIMING_V1/REPORT.json; shooting spectral POINTWISE_SPECTRAL_12000.csv, SUMMARY_6_CONFIGURATIONS.csv, SPECTRAL_REPORT.json; definitive shooting modal MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv, REPORT.json; multi-start FINAL_ANALYSIS.json and RANDOM_MULTISTART_SUMMARY.csv.

Transformations: use the spectral report for root/S5 and the modal report for S8/joint; cross-check (configuration, target_id) cardinality before aggregation. Compute per joint solution is all recorded attempt seconds divided by joint successes. Units: seconds and percent. Convention: method families use the same colors as F06/F07; uncertified is a separate blue category. Limits: direct timing is warm and excludes checkpoint loading/reference scoring; multi-start is retrospective reuse, not a new benchmark; queue time is excluded.

**Provisional legend:** “Accuracy and recorded computational cost for direct inference and classical shooting. Modal certification is sourced from the definitive modal report; 38 uncertified reconstructions remain a separate outcome.”
