# Available timing data audit

The supersonic nearest-anchor direct benchmark is warm CPU, route-preassigned, checkpoint-preloaded and evaluated on 241 modal points; reference scoring is excluded. Supersonic shooting separates initialization, PINN inference, spectral solve and fixed-root modal reconstruction, stopping the modal timer before reference scoring.

The 18,000 subsonic direct records are valid historical three-repeat medians, but they use four Torch threads, include routing and evaluate a variable native grid (about 4,920 points in the archive). Subsonic `solve_total_s` times the spectral root search only; per-point modal durations are absent. Sequential multistart costs are therefore spectral-only sums. These records do not support a homogeneous cross-regime or end-to-end speedup.
