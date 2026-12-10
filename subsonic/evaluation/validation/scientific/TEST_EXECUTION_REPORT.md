# Local test execution

- Repository structural/scientific validator: **PASS**.
- JSON opened: 11,204; CSV opened: 1,455; TSV opened: 223.
- Python files parsed: 1,681, with no syntax failures.
- Classical NPZ archives opened: 2,720; one schema (`p,q,rho,u,v,y`).
- P1/P2 reconstruction suite: 11 tests, 3 passed, 8 explicitly skipped,
  0 failures after path migration fixes.
- Skips are due to unavailable PyTorch or absent optional historical/recomputed
  comparison inputs; they are not counted as scientific validation.
- Checkpoint deserialization/inference canary: **BLOCKED_MISSING_TORCH**.

No training, optimization, shooting, or numerical reproduction was performed.
