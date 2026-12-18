# P2 independent classical reference release V1

All 2,000 coordinates are frozen. No coordinate is replaced; no PINN has been evaluated for reference generation. The original source archives and Jean Zay native outputs must be preserved.

- Primary scoring: 1,000 SUB and 999 SUP locally screened reference eigenpairs.
- Conservative sensitivity scoring: 1,000 SUB and 988 SUP; excludes 11 SUP references whose candidate lies outside the original predictor radius 0.025, but is supported by at least two agreeing continuation endpoints (including at least one original historical witness), with no disagreeing successful endpoints and unchanged numerical certification. Failed continuations are not counted as agreeing.
- P2_SUP_0571: two distinct certified numerical candidates retained in AMBIGUOUS; no selected reference. Both scoring masks are zero for this coordinate. Inference and raw shooting may still be run on all 2,000 coordinates. Report reference coverage separately from method performance.
- Subsonic: strict spectral L40 roots and C1 common modes, not legacy R2 values. Native reference pressure peaks preserved. For recovered SUB_0605, two numerically indistinguishable seeds give the same eigenpair to tolerance; candidate 0 retained deterministically.
- Supersonic: raw roots, including negligible negative real components from roundoff, and strict common modes retained unchanged.
- Local continuation support is not a proof of global branch identity. No training or reference selection after inspecting new neural predictions.
- REFERENCE_POINTWISE.csv is the authoritative scoring mask and selected root table. SUB/SUP_REFERENCE_COMMON241.npz contains the selected p, physical q, native peak and native-peak mask; use historical common-grid peak instead for SUB direct scoring if reproducing that convention.
- Freeze script reproduces the assembled fields from verified compact, recovery, geometry and registry inputs. RELEASE.json additionally records exact outer archive hashes.
