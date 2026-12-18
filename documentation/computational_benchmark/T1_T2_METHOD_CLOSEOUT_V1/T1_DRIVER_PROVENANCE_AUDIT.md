# T1 driver provenance audit

**Version:** V1 — 2026-12-14  
**Scope:** documentary closeout and read-only preflight only. No scientific execution.

## Subsonic

`subsonic/.../KH_SUB_P4_INFERENCE_REPRISE_V4/direct_common_actual_loader.py` (SHA `730676fd22b74a20268c0584057da274cd4d4883772ed10be190d3b206982766`) is the exact common-grid scientific driver. `get_exact_source()` resolves nine historical atlases; `route(atlas['models'],M,eta)` selects the expert; `predictor(campaign,chart,device='cpu')` reconstructs spectrum and fields. The adapter replaces only `safe_stage_load` to read model-only checkpoints; it verifies spectral identity at `1e-10`. Status: **PASS** for scientific call provenance.

The driver also performs reference scoring and output I/O. A future timing adapter must place timers around route/predict only and prove output equivalence; it must not time the scoring branch.

## Supersonic

`TIMING_PLAN.json` proves 51 jobs, 6,000 inferences, one thread, grid 241, five warmups, preloaded checkpoints and excluded scoring/load. It pins the actual wrapper:

`/lustre/fshomisc/scratch/fdb/commun/KH_PINN_SUPERSONIC/benchmarks/shooting/PIPELINE/kh_nearest_shooting_v2.py`  
SHA-256 `fefbf474f222635e292111a18d5709cb2960922fc3691b243e3f04a6116f4105`.

That file is absent locally. `PIPELINE/time_direct_pinn.py` (SHA `4e72e8a75439b0bab83cc59dd19fea45b35191477187d7fa96dd4bf84ee12009`) is related historical code, not a byte-identical substitute. Status: **PARTIAL**. The exact wrapper must be hash-verified remotely before a pilot.

## Routing distinction

Historical final sup timing used a preassigned parent and therefore excluded autonomous routing. T1 V2 requires the real nearest-anchor router in a separate `t_routing` component and in the directly measured total. This resolves the T0 D04 ambiguity.
