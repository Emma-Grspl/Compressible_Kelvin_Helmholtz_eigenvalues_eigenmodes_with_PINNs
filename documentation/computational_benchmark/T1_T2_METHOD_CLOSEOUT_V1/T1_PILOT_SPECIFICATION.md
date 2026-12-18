# T1 deterministic pilot specification

**Version:** V1 — 2026-12-14  
**Scope:** documentary closeout and read-only preflight only. No scientific execution.

## Frozen selection

Select before any timing a deterministic panel covering all 12 configurations, representative modal experts, every routing boundary represented in frozen metadata, near-threshold spectral cases and archived difficult cases. Use only archived scientific metrics for stratification; never inspect new latency to choose cases.

Minimum recommended panel: for each configuration, eight fixed target IDs obtained from quantiles of the frozen target order plus boundary/difficult receipts where available. Freeze the resulting CSV and SHA. Run five warmups per expert and seven individual repeats per point using the exact T1 V2 timer contract.

## Acceptance gate

The pilot passes only if checkpoint/config hashes pass, autonomous routes reproduce receipts, spectral outputs reproduce archived values within historical tolerance, modal fields/metrics reproduce their archived status, all timer components are nonnegative, direct total is measured independently, thread/affinity evidence is captured and no scoring/I/O falls inside timers.

Stop without full T1 if any configuration drifts, if the exact sup wrapper cannot be reconciled, if CPU affinity is ineffective, or if compute-node identity is not captured. Current authorization status: **BLOCKED**; this document is a plan, not permission to execute.
