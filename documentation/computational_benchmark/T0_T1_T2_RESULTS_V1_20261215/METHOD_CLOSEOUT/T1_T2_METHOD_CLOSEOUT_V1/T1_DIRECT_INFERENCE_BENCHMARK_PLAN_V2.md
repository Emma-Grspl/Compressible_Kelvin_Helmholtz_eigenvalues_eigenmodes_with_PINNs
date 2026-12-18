# T1 direct-inference benchmark plan V2

**Version:** V1 — 2026-12-14  
**Scope:** documentary closeout and read-only preflight only. No scientific execution.

## Population and invariant contract

Use the frozen 24,000 physical evaluations: nine subsonic atlas configurations × 2,000 and three supersonic atlases × 2,000. Seven individual repeats yield 168,000 timed repetitions. This count is total, not per configuration. No batching is allowed.

Run on the same reserved CPU compute-node class, one process, one Torch thread and one BLAS/OpenMP/MKL thread, with explicit CPU affinity. Capture hostname, CPU model, microcode where available, Python/NumPy/SciPy/Torch versions and thread variables. A login-node observation is not compute-node validation.

All models are loaded and SHA-verified before timing. Use the common physical grid `numpy.linspace(-12,12,241)`, same dtype, five untimed warmups per loaded expert, seven timed repeats per point, and deterministic interleaving across regime/configuration/repeat. The schedule must be frozen before timing.

## Timers and inclusions

- `t_routing`: autonomous routing only. For the superseded historical sup timing this was preassigned and excluded; T1 V2 must measure it explicitly.
- `t_spectral`: neural input transform and spectral output only, route excluded.
- `t_modal`: effective neural modal reconstruction, output transforms and normalization on 241 points.
- `t_direct_total`: one direct measurement of route + spectral + modal; do not derive it by summing component medians.
- `t_model_loading` and `t_global_preparation`: measured separately, never folded into warm latency.

Exclude TEST-reference loading, alignment for scoring, scientific metrics, CSV/JSON writing and checkpoint loading from warm direct latency. Preserve component and total raw repetitions.

## Routing and repetitions

The route must be computed autonomously from the point and frozen atlas metadata on every timed evaluation if the production method requires routing. Record selected expert and compare against the frozen route receipt outside the timer. Models may be preloaded; route lookup must not be preassigned outside `t_routing` in T1 V2.

Use a seeded Latin/interleaved order over the 12 configurations and seven repeats. Persist the exact schedule and SHA. Analyze at point, configuration and pooled levels with point-cluster bootstrap; do not treat seven repeats as independent physical samples.

## Reporting

Report all-attempt distribution and successful-scientific subset separately, load/preparation costs, component/total medians and p95, and amortized cost `sum(all attempt durations)/number of scientific successes`. Failures remain in the numerator.
