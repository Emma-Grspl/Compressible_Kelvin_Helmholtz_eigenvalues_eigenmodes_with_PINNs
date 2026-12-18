# T0 documentary inconsistencies resolution

**Version:** V1 — 2026-12-14  
**Scope:** documentary closeout and read-only preflight only. No scientific execution.

| ID | T0 wording | Resolved wording | Status |
|---|---|---|---|
| D03 | nine charts | nine subsonic atlas configurations, each with 50 experts; 450 checkpoints total | RESOLVED |
| D04 | preassigned route + neural spectrum | historical sup timing used preassigned routing and excluded route computation; T1 V2 measures autonomous routing separately and in total | RESOLVED |
| M02 | 8,928 roots reconstructed/evaluated | 8,966 certified roots had modal attempts; 8,928 `EVALUATED`; 38 `RECONSTRUCTION_NOT_CERTIFIED` | RESOLVED |
| M03 | 34,581 maximum source population | 31,547 certified-root attempts = 22,581 + 8,966; 31,509 completed `EVALUATED` = 22,581 + 8,928 | RESOLVED |
| fallback terminology | five fallbacks vs maximum ten runs | five ordered solver settings; near the switch, each can try log and linear `c_i`, giving at most ten optimizer runs | RESOLVED |

The T0 files themselves were not edited. Corrections are carried by this closeout and must be applied in any future derived documentation.
