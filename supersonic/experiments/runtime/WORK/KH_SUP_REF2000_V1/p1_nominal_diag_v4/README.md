# P1 nominal integration diagnostics V4

Two P1 points: `(1.60,0.255)` and `(1.75,0.235)`. Source P1 and all historical V1-V3 data are read-only. V4 writes a new directory only.

The V3 spectral re-audit showed acceptance failure exclusively at `accuracy_nominal`, despite better-integrated reference roots. This diagnostic:

- reproduces the nominal residual evaluated directly at strict L50 and at the failed V3 result;
- measures finite-difference Jacobian sensitivity for several perturbation sizes;
- compares optimizer finite-difference steps with exactly the same *nominal ODE integration settings* and multiple starting points;
- records **all** attempts and optimizer reasons (including failed ones).

It **does not** automatically turn a recovered attempt into a scientific certificate, nor change numerical thresholds or source solver files. The next stage is a fully specified V5 algorithm validated across a broad near-neutral pilot, including branch identity, modal convergence and a frozen relative ci criterion.

The `slurm` script requests one CPU and no explicit memory reservation.
