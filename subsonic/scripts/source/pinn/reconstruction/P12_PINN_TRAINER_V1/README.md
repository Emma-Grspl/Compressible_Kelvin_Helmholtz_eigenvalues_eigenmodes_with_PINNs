# P12 PINN/TRAINER RECONSTRUCTED_V1

This directory contains a functional reconstruction scaffold for the two missing P1/P2 modules. It is separate from all frozen experiments and is explicitly **not** historical source restoration.

- `kh_subsonic_pinn.py`: reconstructed fixed-Mach Riccati PINN.
- `kh_subsonic_trainer.py`: reconstructed frozen P1/P2 objective and protocol guards.
- `adapters/certified_residual.py`: hash-pinned loader of the certified residual.
- `compat_src/`: opt-in import adapter for unmodified frozen launchers.
- `tests/`: progressive static, structure, checkpoint and scientific tests.

The trainer refuses missing hybrid anchors and historical audit metrics instead of silently changing the science. Do not run a 20k training campaign until `VALIDATION_REPORT.md` reaches the required validation level.

Run the progressive suite from this directory with
`PYTHONPYCACHEPREFIX=/tmp/p12_reconstruction_pycache python -m unittest discover -s tests -v`.
Tests requiring historical evidence skip explicitly when their environment
variables are absent; a skip is never counted as scientific validation.

The unmodified frozen launchers can import the reconstruction through
`compat_src/`. For a scientifically authorized run they additionally require
`P12_AUDIT_CALLBACK=module:function`; hybrid P2 also requires
`P12_CERTIFIED_ANCHORS_CSV`. These opt-in adapters preserve the historical
launcher call signature while refusing to invent missing classical evidence.
