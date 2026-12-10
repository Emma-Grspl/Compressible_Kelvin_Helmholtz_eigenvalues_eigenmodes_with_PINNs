# KH Supersonic REF2000 — P3 branch and modal qualification V1

**Status: DIAGNOSTICS ONLY. NOT REF2000 CERTIFICATION.**

This kit reads **only the supersonic P1 frozen classical code** and P2 40-point scouting results. No source code, Slurm launcher, classical dataset, Blumen contour, or P1/P2 output is changed. New files are written only to `$WORK/KH_SUP_REF2000_V1/p3_branch_modal_qual_v1`.

## Inputs

- `$WORK/KH_SUP_REF2000_V1/p1_calibration_v1/` — frozen classical snapshot and numerical modal settings
- `$WORK/KH_SUP_REF2000_V1/p1_robust_reaudit_v5/` — verified loader and strict spectral settings
- `$WORK/KH_SUP_REF2000_V1/p2_domain_scout_v1/` — `P2_SCOUT_TABLE.csv`, `P2_SCOUT_SUMMARY.json`, `P2_TARGETS_40.json` and 36 individual `SCOUT.json`
- Blumen digitized CSVs were already evaluated separately; **no Blumen comparisons are required to pass this diagnostic when not geometrically evaluable**.

## Work

- `--prepare` creates task manifest for **50 CPU jobs**: 10 bidirectional alpha continuations (four points per Mach) and **40 modal reconstructions at 3 numerical resolutions**.
- `--preflight` SHA256-checks 39 P2 inputs, validates P1 SHA256 via V5 helper, verifies Python imports from frozen P1 copy, and applies the **provisional spectral screen to all 40 original P2 records** without recomputation.
- Slurm array task IDs `0..9` are bidirectional alpha-continuation tasks. Each starts from the provisional P2 endpoint for that direction. The underlying Riccati equations are unchanged.
- Slurm array task IDs `10..49` independently rebuild one of the 40 complex eigenmodes from the P2 `box_L50` complex eigenvalue, at `modal_coarse`, `modal_nominal` and `modal_strict` resolutions. The script checks phase-aligned core L2, matching mismatch, positive asymptotic decay exponents and constructed far-field tail amplitudes. It also re-checks P2 `box_L50`, `strict_L50_refined`, `box_L60` for spectral consistency, including **both cr and ci separately**.
- `--summarize` produces `P3_QUAL_SUMMARY.json`, `P3_MODAL_SPECTRAL_POINTS.csv`, `P3_SPECTRAL_SETTINGS.csv`, `P3_ALPHA_DIRECTION.csv`. Scientific FAILs are kept as diagnostics, not silently discarded. A Slurm `COMPLETED` status does not mean a point passed.

## Provisional screen thresholds (NOT FROZEN production tolerances)

- All three spectral solver results accepted, positive ci, residual <= `1e-8`.
- Differences between P2 `box_L50` and each of its strict refinements: `abs(delta cr) <= 1e-7`, `abs(delta ci) <= 1e-7`, `relative delta ci <= 0.5%`.
- All three modes reconstructed; for each mode, `gamma_mismatch_at_match <= 1e-6`, `mu_left > 0`, `mu_right > 0`, constructed tail amplitudes <= `1e-5`.
- Phase-aligned nominal/strict modal `p_rel_l2_core <= 1e-3`.
- Forward/backward alpha trajectories must coincide componentwise to `1e-6`, and agree with P2 componentwise to `1e-6`; `relative delta ci <= 1%`.

These settings merely flag points for scientific review; they do not constitute proven error bounds or a finalized tolerance scheme. The reconstruction's exponential tails are **constructed**, not an independent solution of far-field differential equations. The comparison of mode grids is **self-consistency**, not proof of the correct eigenspace. Both alpha continuations start from P2 data, so globally independent branch identity and complete enumeration are not demonstrated. The `M=1` sonic limit and neutral boundary are **not** analytically certified by this kit.

## Run on Jean Zay

```bash
ROOT="$WORK/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"
V5="$ROOT/p1_robust_reaudit_v5"
P2="$ROOT/p2_domain_scout_v1"
P3="$ROOT/p3_branch_modal_qual_v1"
export PYTHONDONTWRITEBYTECODE=1

python "$P3/scripts/kh_sup_p3_branch_modal_qual_v1.py" --p1 "$P1" --v5 "$V5" --p2 "$P2" --out "$P3" --prepare
python "$P3/scripts/kh_sup_p3_branch_modal_qual_v1.py" --p1 "$P1" --v5 "$V5" --p2 "$P2" --out "$P3" --preflight
```

Then submit a smoke array with `--array=4,26%2` (alpha branch M1.4 and modal M1.4, alpha0.05). Only after both succeed, submit the remaining indices `--array='0-3,5-25,27-49%6'`. The Slurm launcher does not contain an account/partition/memory directive; pass `--account=fdb@cpu --partition=cpu_p1` on sbatch. Logs and full scientific results are kept in P3; do not delete failure cases.

## Validation performed on authoring environment

- Python syntax compilation.
- Manifest preparation and preflight against a synthetic 40-row P2 dataset and a local exact copy of the frozen P1 scientific modules.
- Completed actual three-resolution eigenmode reconstruction (M=1.4, alpha=0.05) on a locally reproduced sample, including phase-aligned modal comparison and summary outputs.
- **Full bidirectional P3 continuation on real 40 P2 coordinates has NOT been executed locally.** The numeric result must be assessed on Jean Zay.
