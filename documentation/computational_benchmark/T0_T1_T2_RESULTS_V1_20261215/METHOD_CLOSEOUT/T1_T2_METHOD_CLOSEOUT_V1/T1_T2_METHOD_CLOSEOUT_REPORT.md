# T1/T2 methodological closeout

**Version:** V1 — 2026-12-14  
**Scope:** documentary closeout and read-only preflight only. No scientific execution.

## Executive outcome

T1 is methodologically specified but not executable yet: all 501 checkpoint rows and all 501 configuration rows are locally consistent, while the active Mac Python lacks the scientific packages and the exact final supersonic wrapper is absent locally. T2 is methodologically specified but blocked by an incomplete autonomous root packet. These blockers are independent: T2 does not block recovery and execution of T1.

No benchmark, inference, shooting, root search, modal reconstruction, training or Slurm job was run. Existing scientific files were not edited.

## Verified primary facts

- The shared matching objective returns the raw vector `[kappa_left-kappa_right, q_left-q_right]`; certification uses its Euclidean norm after a fresh evaluation. There is no component-wise normalization denominator.
- Both regimes use DOP853 and `scipy.optimize.least_squares(method="trf", jac="3-point")` with the first certified result among five ordered settings.
- Up to ten optimizer runs are possible because points close to the `c_i=10^-3` switch may try both logarithmic and linear `c_i` parameterizations for each of five settings.
- Subsonic adapts the physical problem by fixing `c_r=0` and raising the global `c_i` ceiling from 0.2 to 1.0. Supersonic keeps `c_r>=0` and `c_i<=0.2` for the audited campaign.
- Subsonic direct provenance is local and exact through `direct_common_actual_loader.py`; it calls historical `route()` and `predictor()` and changes only the loading adapter.
- Supersonic final timing provenance is complete at manifest/result level but only partial at source level: the exact wrapper SHA is declared, and the wrapper is absent locally.

## Populations

| Item | Exact count |
|---|---:|
| T1 physical evaluations | 24,000 (18,000 subsonic + 6,000 supersonic) |
| T1 timed repeats | 168,000 (24,000 × 7), not “24,000 per configuration” |
| Subsonic checkpoints/configs | 450 / 450 |
| Supersonic checkpoints/configs | 51 / 51 |
| T2 subsonic attempts | 24,000 |
| T2 subsonic certified roots | 22,581 |
| Supersonic certified roots | 8,966 |
| Supersonic `EVALUATED` modes | 8,928 |
| Cross-regime certified-root attempts | 31,547 |
| Cross-regime completed `EVALUATED` population | 31,509 |

## Decisions

- T1 methodology: **PASS**; local readiness: **PARTIAL**; pilot authorization: **BLOCKED** pending exact remote wrapper, runtime and compute-node validation.
- T2 methodology: **PASS**; root packet: **PARTIAL**; fixed-root replay and pilot authorization: **BLOCKED** pending remote packet recovery/validation.
- Historical timings remain reusable only within their documented perimeters. They cannot close a fair inter-regime benchmark.
