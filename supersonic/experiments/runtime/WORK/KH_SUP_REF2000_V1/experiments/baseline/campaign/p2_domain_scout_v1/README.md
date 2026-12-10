# P2 DOMAIN SCOUT V1 — exploratory only

This exploratory CPU campaign expands the 4-point P1 pilot to **40 coordinates**, not to 40 certified eigenpairs.

- Eight historical Mach levels (1.00, 1.05, 1.10, 1.20, 1.40, 1.60, 1.80, 1.90) x four representative alpha coordinates (low alpha, two interior quantiles, terminal stored alpha) = **32** provisional witnesses. Their c values from the historical 895-point P0 table are **seeds only**, not proofs of branch membership.
- Four alpha values (0.05, 0.09, 0.14, 0.19) are continued from historical M=1.85/1.90 through M=1.925, M=1.95, M=1.975, M=2.0, checking M=1.95 and 2.0 with three settings = **8** exploratory new targets. If a continuation step fails, the remainder of that alpha chain is tagged NOT_REACHED. NO inference that the unstable branch necessarily exists at all those coordinates.
- **36 independent Slurm array tasks**, with outputs only inside `p2_domain_scout_v1/`. Historical sources never edited; P1 V5 helper performs SHA256 checks and forces frozen P1 imports.
- Each target is tested with box L50, refined strict L50, and box L60, and 5 local initializations exploring both cr and ci. An exploratory candidate requires at least one accepted local root per setting. This is **NOT branch identity or a final numerical convergence certificate**; no eigenmode reconstruction here. Root proximity of 0.02 is an exploratory search heuristic and MUST NOT be adopted as a final threshold. All attempted roots and failures are retained in SCOUT.json.
- `--prepare` writes 36-task frozen manifest from P0 historical table; `--preflight` validates imports and inputs without solves; `--task-index` executes a pilot; `--summarize` aggregates 40 targets including missing and unresolved.

Slurm on Jean Zay: `fdb@cpu`, `cpu_p1`. Do NOT use `--mem*` flags. Launch no more than array `%6` to start; read `squeue`, `sacct`, logs. Never overwrite results or V1-V6.

The intent is to locate numerical/physical **failure regions** and characterize extension toward M=2, before independent branch discrimination, neutral boundary scouting, spectral/modal certification thresholds and 2,000-point coordinate freeze. This is not an independent discovery procedure yet, since continuation is based on historical branch references.
