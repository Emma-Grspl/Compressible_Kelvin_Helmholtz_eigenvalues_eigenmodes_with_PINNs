# Minimal deterministic timing campaign plan — not executed

1. Use one declared CPU model and one physical core; set OMP, MKL and Torch threads to one.
2. Freeze/precompute routes, preload checkpoints, and record loading/routing separately.
3. Use a common 241-point modal grid and identical warm-up/repeat rules; preserve every repeat.
4. Direct PINN: time spectral inference, modal inference and total, excluding TEST scoring.
5. Shooting: time initialization, optional PINN inference, spectral solve, fixed-root modal reconstruction/certification and total, excluding TEST scoring.
6. Cover 18,000 direct subsonic points, 18,000 PINN-seeded points and modal-only timing for the 22,581 archived certified roots in the 24,000-attempt population.
7. Report median, IQR, P95, maximum, total CPU seconds and seconds per joint success with exact conditional populations.
8. Import the measurements into a new release; never overwrite V1.
