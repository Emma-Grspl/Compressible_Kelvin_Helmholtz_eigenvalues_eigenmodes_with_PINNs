# T1 checkpoint and configuration integrity

**Version:** V1 — 2026-12-14  
**Scope:** documentary closeout and read-only preflight only. No scientific execution.

Static SHA-256 verification was performed without loading any Torch checkpoint.

| Regime | Registry rows | Checkpoint PASS | Config PASS | Pipeline/config/checkpoint link PASS |
|---|---:|---:|---:|---:|
| Subsonic | 450 | 450 | 450 | not applicable |
| Supersonic | 51 | 51 | 51 | 51 |
| Total | 501 | 501 | 501 | 51 |

Duplicate checkpoint hashes are not intrinsically failures: reuse is accepted only when the two registry rows preserve their own atlas/configuration provenance. The audit checks row identity, expected path and expected digest; it does not demand 501 unique byte streams.

The supersonic registry's release-relative `01_CHECKPOINTS` and `02_PIPELINES` paths map locally to `supersonic/atlas/checkpoints` and `supersonic/scripts/pipelines`. This mapping is explicit in `LOCAL_REMOTE_PATH_MAPPING.csv`; it is not guessed by the preflight.

The active `python3` is 3.14.0 and has no installed NumPy, SciPy, pandas or Torch packages. This does not invalidate static hashes, but blocks local scientific runtime. No dependency was installed.
