# Scientific source code

- `classical/subsonic/` contains the P0/P4 classical solvers.
- `pinn/p1_p2_partial_snapshot/` preserves the certified residual snapshot.
- `pinn/reconstruction/P12_PINN_TRAINER_V1/` is a clearly marked maintainable
  reconstruction, not claimed as historical source restoration.
- `atlas/paths.py` resolves and verifies the canonical P3 inference weights.
- `shooting/` and `evaluation/` are the homes for future portable interfaces.

Frozen P3 and P4 code remains inside `results/p3` and `results/p4` to preserve
campaign-relative layout and SHA256 evidence.
