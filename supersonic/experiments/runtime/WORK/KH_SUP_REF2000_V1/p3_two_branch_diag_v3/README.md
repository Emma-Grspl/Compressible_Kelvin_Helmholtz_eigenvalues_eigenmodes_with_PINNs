# KH supersonic P3 — targeted two-branch diagnostic V3

## Scientific rationale

P3 V2 exposed two unresolved cases:

- `(M, alpha)=(1.05, 0.05)`: descending continuation from alpha=.14 becomes blocked near alpha=.12023679, with ci≈.19993664, almost exactly the historical optimizer upper bound `ci_upper=0.2`.
- `(1.10, 0.09)`: the P2 and descending-continuation eigenvalue candidates have ci≈.18499191 and ci≈.10920694, both with cr≈0, suggesting distinct local roots.

**This is an exploratory diagnostic, not a 2000-eigenpair certificate.** No P1, V5, P2, P3, or P3-V2 input/source/results are modified. The `ci_upper=0.5` override applies in memory in task 0 only; `root_tolerance=1e-8` and strict ODE integration settings are not relaxed. Task 1 retains the historical `ci_upper=0.2`.

## Work breakdown

* Array task `0`: resume the *actual V2 descending-trace root*, not a P2 re-anchoring, slightly below alpha=.1202368; change `ci_upper` from 0.2 to 0.5 only for this diagnostic; continue adaptively to alpha=.05 if possible, record every rejected/accepted attempt and checkpoints. Audit available strict roots with `box_L50`, `strict_L50_refined`, `box_L60`; reconstruct nominal and strict modes at the final point (if strict checks pass).
* Array task `1`: start independently at each of the P2 high-ci and V2 low-ci roots for M=1.10, alpha=.09. Each receives a five-seed numerical check across 3 strict ODE configurations. Reconstruct nominal and strict modes for each candidate when strict spectral checks pass, saving mode arrays as compressed NPZ; calculate common-grid phase-normalized overlap.

Output has `results/task_000/CONTINUATION.json`, `results/task_000/RESULT.json` and `results/task_001/RESULT.json`, with `DONE.json` separately indicating execution completion, not scientific certification. Both tasks preserve the SHA256 manifest `INPUT_SHA256.json`.

## Usage

Place the contents of this directory in `$WORK/KH_SUP_REF2000_V1/p3_two_branch_diag_v3/`.

On Jean Zay:

```bash
ROOT="$WORK/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"; V5="$ROOT/p1_robust_reaudit_v5"
P2="$ROOT/p2_domain_scout_v1"; P3="$ROOT/p3_branch_modal_qual_v1"
V2="$ROOT/p3_gap_recovery_v2"; V3="$ROOT/p3_two_branch_diag_v3"
SCRIPT="$V3/scripts/kh_sup_p3_two_branch_diag_v3.py"

python "$SCRIPT" --p1 "$P1" --v5 "$V5" --p2 "$P2" --p3 "$P3" --v2 "$V2" --out "$V3" --prepare
python "$SCRIPT" --p1 "$P1" --v5 "$V5" --p2 "$P2" --p3 "$P3" --v2 "$V2" --out "$V3" --preflight
```

Launch `sbatch --account=fdb@cpu --partition=cpu_p1 --array=0-1%2 ... "$V3/scripts/kh_sup_p3_two_branch_diag_v3.slurm"` only if preflight succeeded. Run `--summarize` after both tasks finish.

**Interpretation**: successful L50/L50 refined/L60 agreement plus modal self-consistency supports the existence of a numerical eigenpair; it does not independently prove global branch identity or completeness. The existence of two distinct positive-growth eigenvalues at the same (M,alpha) is not an error if both meet numerical/physical checks. Blumen contours are additional physical checks with componentwise absolute tolerance <1e-2 only where geometrically evaluable; absence of coverage is not rejection.
