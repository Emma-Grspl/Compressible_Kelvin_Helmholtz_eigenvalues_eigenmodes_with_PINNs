# T2 shooting and modal timing plan V2

**Version:** V1 — 2026-12-14  
**Scope:** documentary closeout and read-only preflight only. No scientific execution.

## Fixed-root modal pilot

T2's primary missing measurement is modal reconstruction on frozen certified roots. The pilot has 12 strata: nine subsonic PINN-seeded configurations and three random seeds. Select 64 frozen certified roots per stratum before timing (768 roots), with seven repeats (5,376 modal timings). Use deterministic quantile selection over target order augmented by archived difficult/failure-adjacent roots; selection cannot depend on new runtime.

Warm the code path without changing root data. Use one CPU thread, explicit affinity, the same compute-node class as T1, and 241 points on `[-12,12]`. Time effective fixed-root nominal/strict reconstruction and normalization/interpolation required by the method. Stop the timer before TEST-reference loading, alignment, scoring, output serialization and receipt hashing.

## Optional spectral pilot

An optional 384-case spectral replay (32 per stratum) may later validate same-hardware shooting costs, but it is **not authorized** by this closeout. It must remain a separate job/manifest and must never be invoked by the fixed-root adapter.

## Historical populations

Supersonic has 8,966 certified roots with a modal attempt: 8,928 `EVALUATED` and 38 `RECONSTRUCTION_NOT_CERTIFIED`. The 38 are not no-root cases and must be retained in all-attempt cost statistics. Cross-regime certified-root attempts total 31,547; completed `EVALUATED` outcomes total 31,509. Do not use the former T0 value 34,581.

Report all attempts, certified outcomes, failure categories and amortized costs separately. Never encode unavailable subsonic modal time as zero.
