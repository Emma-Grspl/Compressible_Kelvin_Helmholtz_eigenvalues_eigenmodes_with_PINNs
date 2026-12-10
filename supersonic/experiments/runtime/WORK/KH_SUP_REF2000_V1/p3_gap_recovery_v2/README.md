# Supersonic Kelvin–Helmholtz — P3 targeted gap recovery V2

This pilot is **NOT** REF2000 certification. It operates **only on supersonic sources and outputs**. Never change `p1_calibration_v1`, `p1_robust_reaudit_v5`, `p2_domain_scout_v1`, `p3_branch_modal_qual_v1` or digitized Blumen CSVs. New V2 results go in the separate `p3_gap_recovery_v2` directory.

## Findings from P3 V1 (40 spectral points)

- **40/40 spectral screens pass** at the P3 provisional tolerances.
- **37/40 modal screens pass** because three `modal_coarse` matching errors slightly exceed `1e-6`. For those three points, `modal_nominal` and `modal_strict` are much more accurate, with phase-aligned nominal-versus-strict core L2 below `1e-5`. Preserve the coarse errors as convergence evidence, *not* as a defect to silently delete.
- **25/40 bidirectional alpha checks pass**, while **15 are noncomparable** because one of the original four-point continuations halted. No resolved forward/backward pair disagreed. Five Mach groups need more careful step control: `M=1.0`, `1.05`, `1.1`, `1.2`, `1.6`. The P3 original direct secant predictor crossed large spectral changes and sometimes clipped `ci`.
- Manually digitized Blumen contours: absolute discrepancy `<1e-2` for either component **where evaluable** is acceptable. Lack of Blumen contour coverage is never an automatic failure.

## V2 operations

`--prepare` performs **NO numerical solves**. It fingerprints the P1/P2/P3 input snapshots, identifies five affected Mach groups, and writes:

- `V2_TASKS.json` — five affected groups (20 target coordinates, 15 originally missing bidirectional checks).
- `V2_INPUT_SHA256.json` — source/data fingerprints.
- `V2_MODAL_STRICT_NOMINAL_REVIEW.json` — all 40 modal screening decisions under a *provisional strict+nominal* convergence interpretation. Original P3 modal screen failures are preserved and explicitly reported.

`--preflight` verifies immutable inputs, P1 scientific imports, and `box_L50` solver interfaces. From here all source imports must resolve within the frozen P1 copy.

`--task-index 0..4` runs five **targeted** bidirectional alpha continuations (the task map appears in `V2_TASKS.json`). The algorithm uses the corresponding P2 `box_L50` eigenvalue to start each **endpoint** direction, and subsequently seeds from **only the previously accepted continuation root**, never from the P2 target root. Initial max alpha increment `0.0125`; on convergence failure it halves the increment down to `0.0001` and records every step and optimizer attempt. A complex jump > `0.025` per local step is not silently accepted. When a track reaches a P2 endpoint, its complex value must agree componentwise within `1e-6` and in relative `ci` to 1%; otherwise the track is flagged `REACHED_OTHER_CANDIDATE` and stopped, without reanchoring. These thresholds remain *provisional*. Computational cost varies with local difficulty; a step budget is enforced. Capturing errors is part of the scientific output.

`--summarize` reports the 25 original P3 branch passes, any newly recovered comparisons, and strict+nominal modal pass counts without overwriting the previous reports.

**Important limitations**: both directions start from P2 endpoints, so even a 40/40 success would establish *local consistency*, not independent global root enumeration. The eigenmode tail amplitudes reported by P3 were analytically constructed; their magnitude by itself is not an independent far-field residual. This pilot does not introduce a numerical certificate for the sonic limit or the neutral boundary. The 2000 eigenpairs have NOT been generated/certified.

## Jean Zay commands

Prepare and preflight:

```bash
ROOT="$WORK/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"; V5="$ROOT/p1_robust_reaudit_v5"
P2="$ROOT/p2_domain_scout_v1"; P3="$ROOT/p3_branch_modal_qual_v1"
V2="$ROOT/p3_gap_recovery_v2"
export PYTHONDONTWRITEBYTECODE=1
python "$V2/scripts/kh_sup_p3_gap_recovery_v2.py" --p1 "$P1" --v5 "$V5" --p2 "$P2" --p3 "$P3" --out "$V2" --prepare
python "$V2/scripts/kh_sup_p3_gap_recovery_v2.py" --p1 "$P1" --v5 "$V5" --p2 "$P2" --p3 "$P3" --out "$V2" --preflight
```

**Smoke test:** V2 task 4 should be `M=1.6` (one original missing point); use `--array=4 --time=03:00:00` with account `fdb@cpu`, partition `cpu_p1`, output and error under `$V2/logs/`. **Do not submit the other four** unless the job is Slurm `COMPLETED 0:0` and `results/task_004/DONE.json` and `BRIDGE_RESULT.json` exist. A recorded scientific non-pass does *not* mean a job infrastructure failure.

Then `--array='0-3%2'` for the remaining four Mach groups. Run `--summarize` after all five tasks. Typical fields of scientific interest: `V2_SUMMARY.json`, plus per-task `BRIDGE_RESULT.json`, especially failed steps, their optimizer messages/residuals, and possible `REACHED_OTHER_CANDIDATE` transitions.

**No `set -e` in the interactive SSH shell.** Missing results or failed scientific criteria should show an error but not close the session.

## Development validation

- Python compilation; no mock methods invented for science.
- The solver is called through the existing `campaign.solve_once` and `campaign.solver_parameterization` APIs used by P3 V1.
- The modal screen unit test reproduces the three P3 coarse matching warnings and confirms they are strict+nominal passes with warnings retained.
- Synthetic analytic-branch bidirectional continuation test reaches all four endpoints and matches in both complex components.
- Real five-group scientific output has **not** been executed locally and must be checked on Jean Zay.
