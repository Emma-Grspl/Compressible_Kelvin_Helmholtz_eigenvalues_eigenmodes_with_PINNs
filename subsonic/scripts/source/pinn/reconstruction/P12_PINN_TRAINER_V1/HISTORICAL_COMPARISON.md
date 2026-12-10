# Historical comparison

## Model alternative

The local alternative contains a compatible fixed-Mach implementation plus later multi-Mach and transfer utilities. Its SHA differs from the expected historical source. `RECONSTRUCTED_V1` retains only the fixed-Mach interface needed by P1/P2 and adds explicit `predict()` and schema helpers. Checkpoint aliases `mode_net.*` and `mode_nets.0.*` are supported, but exact historical key compatibility remains unvalidated.

## Trainer alternative

The local alternative is a broad experimental trainer containing many objectives outside P1/P2. Its dataclass lacks the `seed` and `deterministic` fields that the frozen P1/P2 launchers pass, so it cannot be substituted directly. `RECONSTRUCTED_V1` restores these interface fields, narrows active losses to the frozen Riccati P1/P2 objective, and refuses unsupported adaptive sampling.

The reconstruction differs intentionally in three safety-critical ways:

1. Hybrid targets must be supplied explicitly; no classical values are fabricated.
2. Historical best-model selection requires an injected audit callback; training refuses to proceed silently without it when the frozen audit is enabled.
3. No full training is launched or claimed validated. Checkpoint and numerical equivalence remain blocked.

To keep the frozen launcher signatures usable without silently embedding new
reference values, the reconstruction offers two opt-in adapters:
`P12_CERTIFIED_ANCHORS_CSV` for the hybrid targets and
`P12_AUDIT_CALLBACK=module:function` for historical best-model selection.
Their evidence must be certified independently before use.

The reconstructed history preserves the historical P1/P2 column names for
the active and explicitly disabled loss terms. Values supplied by an external
audit callback are appended to the same row. Column compatibility does not
establish numerical training equivalence.

Neither reconstructed file has, or is intended to have, the missing historical SHA256.
