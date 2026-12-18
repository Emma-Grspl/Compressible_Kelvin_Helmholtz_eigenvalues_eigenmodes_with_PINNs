# Asset data dependencies

## Dependency classes

| Class | Canonical sources | Consumers | Mandatory checks |
|---|---|---|---|
| Classical FIX1 | 03_REFERENCES/REF2000_CLASSICAL_2000.csv, CLASSICAL_FINAL_REPORT.json, point modes/certificates | F01, F04, S01, S10 | 2,000 unique target IDs; hashes resolve; no neutral-boundary claim |
| Routing and supervision | FIXED_ROUTING_2000.csv, MODEL_REGISTRY.csv, 02_PIPELINES/*/*/TRAINING_PIPELINE.json and dependencies | F02, T01, S02–S04 | 17 parents; 246 unique coordinates; 358 local allocations; spectral/modal coordinates match |
| Direct evaluation | three 04_RESULTS/*/POINTWISE_FIX1_2000.csv, SUMMARY.json, robustness CSVs | F03–F05, F07, T02–T03, S11–S12/S17–S18 | 2,000 rows per atlas; unique target IDs; fixed routing; pass totals match reports |
| Direct modal fields | not currently present | F04 field panels, S10 | requires authorized frozen inference/export; see below |
| Shooting spectral | SPECTRAL_FIX1_V1/POINTWISE_SPECTRAL_12000.csv, summary, report | F06b, spectral columns of T03, S13–S15 | 12,000 rows; six × 2,000; root/S5 only |
| Shooting modal/final | MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv, REPORT.json, SUMMARY_PER_PINN.csv, per-task modes | F06c–d, F07, T03, S14/S16–S18 | join cardinality; modal status; 38 uncertified preserved |
| Multi-start | FINAL_ANALYSIS_V1/FINAL_ANALYSIS.json, RANDOM_MULTISTART_SUMMARY.csv | F06e–f, T03, S15 | budgets 1–3; all orders; retrospective flag |
| Timing | direct timing report; shooting final pointwise/report | F07, T03, S18 | hardware; warm/cold; inclusions; missing-vs-zero |
| Ablations/history | 05_ABLATIONS/*, selected configs and histories | S05–S09 | protocol compatibility; parent/baseline identity |

## F04 missing-field dependency

The direct evaluator 08_RUNTIME/WORK/KH_SUP_COMPOSITE17_FIX1_EVAL_V3_20261207/evaluate_v3.py writes scalar predictions/metrics only. The scorer reconstructs or directly evaluates fields in memory and discards them. Shooting MODES_S8_GRID.npz files contain classical shooting reconstructions and cannot substitute for direct neural fields.

Only three frozen targets may be exported initially: 667 (typical), 48 (difficult), and 6 (PINN_02). The exact checkpoints, reference hashes, representations, arrays, mask, gauge, and metadata are specified in F04_INFERENCE_EXPORT_SPEC.md. This is a new inference/export and therefore remains unauthorized in the present phase.

## Stability-boundary dependency

The FIX1 CSV contains unstable references only. Historical neutral_alpha_* columns are fitted estimates/brackets used in older continuation logic, while the production documentation says its alpha support is not a reconstructed neutral boundary. CLASSICAL_FINAL_REPORT.json records global_blumen_branch_certification_newly_proven: false. Consequently, no F01 boundary data dependency is considered satisfied.

## PINN_02 dependency

Use PINN02_ACTIVE_CONFIGURATION_AUDIT.md before extracting T01/F02 fields. In particular, do not report loss_weights, alpha_split, or alpha_gate_width as active PINN_02 controls. Its active modal outputs are complex pressure and physical derivative under p_scaled.

## Shooting join rule

Never infer S8 from POINTWISE_SPECTRAL_12000.csv. For any shooting configuration/target summary:

1. validate the spectral row from the definitive spectral product;
2. validate the modal/final row from MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv;
3. use modal_status, modal_pass, joint_pass, and modal_seconds from the latter;
4. preserve unknown/uncertified as a category;
5. abort on duplicate or missing (configuration,target_id) keys outside documented no-root/modal-unavailable states.

## Builder contract

Builders must be read-only with respect to source evidence and write only below 09_ARTICLE_ASSETS/generated/<asset_id>/. Each builder must emit plot-ready CSV/NPZ, a manifest of input/output SHA-256 values, frozen style settings, row counts, pass-count assertions, and the exact command. Builders may not import campaign entry points capable of training, shooting, or overwriting results.

