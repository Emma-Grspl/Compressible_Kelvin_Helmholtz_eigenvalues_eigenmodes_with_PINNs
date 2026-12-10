# Validation report

## Status matrix

| Criterion | Status | Evidence |
|---|---|---|
| `HISTORICAL_EXACT` | `BLOCKED` | No local candidate matches either expected SHA256. |
| Static source/interface evidence | `VALIDATED` | AST parsing, frozen launcher/config inspection, certified residual hash. |
| `RECONSTRUCTED_STRUCTURE_VALIDATED` | `BLOCKED` | Runtime tests are implemented, but local Python has no PyTorch. |
| `RECONSTRUCTED_INFERENCE_VALIDATED` | `BLOCKED` | Historical P1/P2 checkpoints are not local. |
| `RECONSTRUCTED_TRAINING_VALIDATED` | `BLOCKED` | Requires runtime structure pass, certified hybrid anchors, historical audit callback and checkpoint comparisons. |

## Tests provided

- `test_static_protocol.py`: launchers, five P1 seeds, 20k protocol and four P2 anchors.
- `test_runtime_structure.py`: imports, model shape, positive CI, certified residual, losses and backward; also imports frozen runners through `compat_src`.
- `test_checkpoint_compatibility.py`: strict P1, P2 physics and P2 hybrid checkpoint loading.
- `test_scientific_inference.py`: CI/kappa/q comparison on certified reference points.
- `test_historical_outputs.py`: deferred recomputation of saved loss states and comparison of recorded P1/P2 metric tables.

## Local execution

Local result: **11 tests discovered; 3 passed; 8 explicitly skipped**.
The three static tests pass. Runtime tests are skipped because `torch` is
unavailable in both the system and bundled Codex Python; evidence-dependent
comparisons also skip when their explicit inputs are absent. No training,
shooting or scientific evaluation was executed.

Run later in the reconstructed environment:

```bash
python -m unittest discover -s tests -v
```

Set the checkpoint variables listed in `CHECKPOINT_REQUIREMENTS.csv` for compatibility tests. Set `P12_SCIENTIFIC_CHECKPOINT` and `P12_REFERENCE_POINTS_CSV` for numerical inference comparison.
Set `P12_HISTORICAL_LOSS_STATE` for deterministic loss recomputation. Set
`P12_RECORDED_METRICS_CSV` and `P12_RECOMPUTED_METRICS_CSV` for table-level
scientific comparison; optional key/metric/tolerance variables are documented
in the test source.
