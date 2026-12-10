# Scientific discrepancies and unresolved points

## Resolved by inspection

- `BENCHMARK_DESIGN.json` says random distribution and solver parameters were pending historical source recovery. The transferred SHA-pinned `s4ab_final_4methods_v1_1.py` and `p1_riccati_physical_v1.py` contain both. The design file should remain frozen; later documentation records the recovered values.
- The four additional pinned checkpoints are identifiable in `CENTRALIZED_CHECKPOINT_INVENTORY.csv` as `P01_SPEC`, `P01_SPEC_PSCALED`, `P02_SPEC`, and `L04_N120_A`.

## Still unresolved or qualified

- Exact historical schedules for REFERENCE PINN_02 and PINN_16 were not recovered. Their records state `USER_APPROVED_STANDARD_BASE_SCHEDULE`; this is reported, not silently promoted to historical fact.
- The classical final report does not prove a new independent global branch certification; provenance is inherited.
- `scientific_results_complete` and `standalone_runtime_certified: false` coexist. The results are complete, but standalone replay portability is not certified.
- No local execution validates checkpoint loading, inference, or classical reconstruction on macOS.
- The selected atlas and REF2000 development use preclude an untouched-test interpretation.
