# KH SUP REF2000 — targeted recovery V3

This is a **diagnostic re-screen**, not an automatic scientific branch acceptance. Original `ref2000_production_v2` and the 1,978 screened eigenpairs are read-only. The 22 V2 anomalies are exactly 5 at M=1.025, 14 at M=1.075, and 3 at M=1.175 (target ID 343 alone is REVIEW_SPECTRAL). The original interpolated reference seed is not sufficient to establish branch identity near M≈1.

The driver imports the **actual V2 installed scientific code** rather than replacing the frozen P1 solver or changing its tolerances. It obtains distinct converged roots from the original V2 attempt records, moves each accepted root into a new local seed, and re-runs the same three spectral and two modal screens. It preserves the strict-mode NPZ in the V3 task directory. It also records the nearest already-screened same-M neighbors and componentwise Blumen comparison when local digitized coverage permits. A result that passes numerical screens is marked as a **candidate pending branch continuity**, never silently appended to the V2 dataset.

## Install
On your Mac, extract the zip and rsync `KH_SUP_REF2000_RECOVERY_V3/` into `$WORK/KH_SUP_REF2000_V1/ref2000_recovery_v3/` on Jean Zay. This README and the scripts are the only package contents.

## Jean Zay

```bash
ROOT="$WORK/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"
V5="$ROOT/p1_robust_reaudit_v5"
P2="$ROOT/p2_domain_scout_v1"
BLUMEN="$WORK/These_PINN_KH_RT/KH_RT_Blumen/supersonic"
REF="$ROOT/ref2000_production_v2"
OUT="$ROOT/ref2000_recovery_v3"
SCRIPT="$OUT/scripts/kh_sup_ref2000_recovery_v3.py"
python "$SCRIPT" --ref "$REF" --p1 "$P1" --v5 "$V5" --p2 "$P2" --blumen "$BLUMEN" --out "$OUT" --prepare
( cd "$P1/code" && PYTHONDONTWRITEBYTECODE=1 python "$SCRIPT" --ref "$REF" --p1 "$P1" --v5 "$V5" --p2 "$P2" --blumen "$BLUMEN" --out "$OUT" --preflight )
```

Smoke task indices: `0` (target 66), `5` (target 146), `21` (target 343). Launch these first. If successful, launch `1-4,6-20%4` (19 remaining). The Slurm script uses the paths above; `sbatch --account=fdb@cpu --partition=cpu_p1 --array='0,5,21%3' ...`. Do not run with `set -e` in an interactive SSH session.

Summary:
```bash
python "$SCRIPT" --ref "$REF" --p1 "$P1" --v5 "$V5" --p2 "$P2" --blumen "$BLUMEN" --out "$OUT" --summarize
cat "$OUT/V3_RECOVERY_SUMMARY.json"
```

Numerical PASS in V3 **does not imply validated Blumen branch**. Non-evaluable digitized curves are never counted against a root. Any local Blumen disagreement over 1e-2 is explicitly `REVIEW_DISCREPANCY`. A different root than P0/P2 requires branch tracing, not a larger allowed seed-distance. For this reason the report has `blumen_branch_newly_certified=0` by design. Scientific status after recovery remains diagnostic until branch attribution and final independent certification.
