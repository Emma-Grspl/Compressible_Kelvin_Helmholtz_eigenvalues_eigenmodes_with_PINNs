# REF2000 production V1 — Blumen branch, 2 000 numerical targets

Scope is **supersonic KH only**, no edits to frozen P1/P2/P3 sources/results and no CGL/subsonic actions.

- **41 Mach levels** `1.000, 1.025, ..., 2.000`.
- **Exactly 2 000 target coordinates**: 32 levels contain 49 alpha points, nine levels contain 48. The alpha support is interpolated between the min/max **P2 explored** coordinates, NOT a reconstructed neutral boundary. The original 40 P2 coordinates are included exactly.
- Each target has a predictive seed from historical **P0** dense Blumen-selected branch, superseded by **P2** anchors at exact coordinates. These are **predictors only**; the new root must numerically converge near that branch prediction. It will **not** replace the desired Blumen branch by the largest-ci root. Root search `ci_upper` expands from 0.2 to 0.5 in memory, to avoid suppressing real alternate roots; an on-branch absolute complex-distance screen of 0.025 detects implausible switches. This screen is a heuristic, not a proof of branch identity. Unresolved roots are recorded, NOT replaced.
- Every target: L50, refined L50, L60 spectral checks, componentwise delta <=1e-7, relative ci delta <=0.5%, residual <=1e-8. If all pass, nominal+strict modes, normalized L2 <=1e-3, match <=1e-6, positive decay. The coarse modal grid is deliberately excluded from the acceptance screen following the 3 P3 edge-case warnings. Full 8-setting historical certification is still a separate subsequent step.
- Blumen digitized wide CSVs are hashed and read with **X directly as Mach** (never add 0.9); local geometric isoline interpolation applied in final summary. Where evaluable, `|cr - cr_Blumen| <1e-2` and `|ci - ci_Blumen| <1e-2`. Uncovered/ambiguous data are **not failures**. No extrapolation or physical neutral-curve assumptions.
- **205 Slurm array jobs**, five contiguous chunks per Mach, 8 to 10 points each; `--array=0-204%6`. Per-target output includes JSON and, if available, strict mode `.npz`; a block `BLOCK_DONE.json` signifies computational completion, not certification. An incomplete point directory is quarantined for manual assessment; it is NEVER silently overwritten.
- `--prepare` freezes targets and input hashes; `--preflight` checks frozen P1 code imports plus all manifest input hashes; `--task-index` calculates one block; `--summarize` emits `REF2000_PRODUCTION_SUMMARY.json` and `REF2000_POINTS_STATUS.csv` (may be run during production).
- **Honesty:** 2 000 requested target coordinates **does not guarantee 2 000 certified eigenpairs**; unresolved/suspicious roots remain flagged for targeted repairs. Screen pass also is not yet publication-grade certification, which requires independent residual/branch tests, full eight-setting verification, and modal independent physics residual as laid out in prior REF2000 roadmap.

## Operating sequence

1. On Mac, transfer archive contents with `rsync --ignore-existing` to `$WORK/KH_SUP_REF2000_V1/ref2000_production_v1`.
2. On Jean Zay, run `--prepare`, then `--preflight` with the same P1/V5/P2/Blumen/OUT arguments.
3. Submit smoke array `0,10,80,200%2`; check `sacct`, `.out/.err`, 4 `BLOCK_DONE.json` and the scientific per-point screens.
4. Submit remaining indices: `1-9,11-79,81-199,201-204%6` (201 jobs), only after smoke and no active original array. `sbatch --parsable` stdout contains numeric ID; warnings on stderr may occur even on success — capture them separately.
5. Check progress; run `--summarize` and inspect `review_required`, Blumen discrepancies, unresolved points. Never declare 2000 certified from this initial production screen.

Use account `fdb@cpu`, partition `cpu_p1`, **no --mem**. `PYTHONDONTWRITEBYTECODE=1` prevents code cache mutations to frozen source.
