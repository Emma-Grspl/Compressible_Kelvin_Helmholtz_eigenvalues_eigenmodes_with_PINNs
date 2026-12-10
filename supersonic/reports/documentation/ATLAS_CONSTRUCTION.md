# Atlas construction

Seventeen local experts cover the supersonic `(Mach, alpha)` domain. Fixed routing for the 2,000 FIX1 targets is stored in `03_REFERENCES/FIXED_ROUTING_2000.csv`. The selected atlas has 358 supervised anchor allocations; the same geometries, coordinates, and parent configurations are reused for SEED_2345 and SEED_3456.

The selected atlas arose from development and ablation decisions. The new seeds are robustness retrainings, not fresh resampling of data geometry. Across the 17 experts, anchor allocations range from 12 to 40 and sum to 358. See `06_MANIFESTS/MODEL_REGISTRY.csv` for domains, architectures, seeds, checkpoint identities, and per-expert results.
