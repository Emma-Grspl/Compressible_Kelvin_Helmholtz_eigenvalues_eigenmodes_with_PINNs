# P1/P2 dynamic validation — results V1

## Run identity

- Date UTC:
- Jean Zay job IDs, CPU / GPU:
- Package SHA256 inventory:
- Python:
- PyTorch:
- CUDA and GPU:

## Checkpoint provenance

| Canary | Expected SHA256 | Observed SHA256 | Size | Source path | Status |
|---|---|---|---:|---|---|
| P1 physics-only seed 1234 | `94ca53fd046e2878bc12748572b3d5583c14c545c956c8b1dc7c7dd92866cc92` | | 657337 | | |
| P2 physics-only seed 1234 | `78822397b7923c1bd6b393474edcfd0c6f6fbcf5ae84ba77fbd5506cec1374e5` | | 657337 | | |
| P2 hybrid seed 1234 | `05dc8d9aec3a08bd9c43bf844de78fd51d7e53012d02d039cfd4757dd24369dd` | | 657337 | | |

## Validation levels

| Level | CPU | GPU | Evidence / incompatibility |
|---|---|---|---|
| Imports and controlled provenance | | | |
| Residual, losses, backward | | | |
| Native `load_state_dict(strict=True)` P1 | | | |
| Native `load_state_dict(strict=True)` P2 physics | | | |
| Native `load_state_dict(strict=True)` P2 hybrid | | | |
| P1 terminal spectral inference | | | |
| P2 121-point spectral inference | | | |
| Raw modal inference | | | Expected `BLOCKED_RAW_REFERENCE_ABSENT` unless new certified raw profiles are supplied. |
| Historical training equivalence | | | No full training authorized. |

## Numerical comparison

- Tolerances used:
- Number of scalar comparisons:
- Maximum absolute difference:
- Maximum relative difference:
- Failed rows:

## Final classification

- `HISTORICAL_EXACT`: **BLOCKED** for source code unless the two historical source SHA256 are recovered.
- `RECONSTRUCTED_STRUCTURE_VALIDATED`:
- `RECONSTRUCTED_INFERENCE_VALIDATED`:
- `RECONSTRUCTED_TRAINING_VALIDATED`:
- Remaining blockers:

Do not change the reconstruction in response to a failure until the relevant
schema JSON, strict-loader exception and numerical difference rows have been
archived and reviewed.
