# Scientific data audit

## Atlas and supervision

All 51 model pipelines were inspected through their resolved configurations, spectral datasets, modal indices, and mode hashes. Each dataset row used as a training anchor (`mach_split=train` and `usable_as_training_anchor`) was matched to the modal index at rounded `(Mach, alpha)` precision, and `cr`/`ci` were compared numerically.

Result: 1,074 allocations (358 in each atlas), 246 unique coordinates across the atlas, 1,074 referenced mode files verified by SHA-256, and zero missing coordinate, value mismatch, hash mismatch, or configured-count mismatch. The same 358 geometry/anchor allocations are reused for both robustness seeds. This verifies the complete-triplet supervision contract; it does not count unlabelled physics collocations as anchors.

## Classical FIX1

`REF2000_CLASSICAL_2000.csv` contains 2,000 rows and 2,000 unique `(Mach, alpha)` pairs. Its measured SHA-256 exactly matches the expected canonical digest. `CLASSICAL_FINAL_REPORT.json` records 2,000 recomputed references, 2,000 native mode arrays, 17,202,000 long-form modal rows, and explicitly states that a new global Blumen-branch proof was not established. The modal tree is reachable via the internal `REF2000_FIX1` symlink.

## Scoring

S5 requires all five conditions: `|Δcr| <= 0.01`, `|Δci| <= 0.01`, relative errors using denominator `max(|reference|, 0.05)` no greater than 0.10, and `alpha*|Δci| <= 0.002`. S8 uses a 241-point grid on `[-12,12]`, a reference-amplitude mask at 2% of maximum, at least 32 retained points, complex phase alignment, and thresholds `p_rel_l2 <= 0.35`, `p_overlap >= 0.90`, `dp_overlap >= 0.80`. Joint success is S5 and certified S8.

The direct counts in `04_RESULTS/SUMMARY.json` reproduce 1,929/1,995/1,924; 1,858/2,000/1,858; and 1,877/1,996/1,877. Pooled counts are 5,664/5,991/5,659.

## Shooting

The final root table has 12,000 rows. The pinned runner recovers the random distribution omitted from the earlier design placeholder: `cr ~ Uniform(0.02,0.60)` and `log(ci) ~ Uniform(log(1e-4),log(0.15))`, with a deterministic SHA-256-derived seed from method family, campaign seed, and target ID. PINN initialization is unjittered in the final benchmark and only projected to admissible bounds.

The solver uses DOP853 integration and trust-region reflective least squares with three-point Jacobians. Root tolerance is `1e-8`, maximum optimizer evaluations 100, and five fallback integration settings progress from extent 20/rtol 1e-9/atol 1e-11 to stricter/larger or shifted matching configurations. A converged root must also satisfy `cr >= 0` and `ci > 0`; physical correctness is assessed separately by S5/S8.

Joint shooting counts are 1,944, 1,952, and 1,958 for the three PINN-seeded atlases, and 1,077, 1,010, and 992 for the random campaigns. Thirty-eight mode reconstructions are uncertified and excluded. Retrospective multi-start evaluates six permutations of the same three random campaigns and is not new independent data.

## Timing

Direct timing excludes checkpoint loading and reference scoring; routing is preassigned. It includes tensor construction/inference and modal field reconstruction as implemented by `time_direct_pinn.py`. Shooting timing retains failed attempts and records initialization, PINN inference where applicable, solve, reconstruction, objective calls, and integration failures. Pooled all-attempt means are 11.3556 ms direct, 1.7072 s PINN-seeded shooting, and 19.5573 s random shooting.
