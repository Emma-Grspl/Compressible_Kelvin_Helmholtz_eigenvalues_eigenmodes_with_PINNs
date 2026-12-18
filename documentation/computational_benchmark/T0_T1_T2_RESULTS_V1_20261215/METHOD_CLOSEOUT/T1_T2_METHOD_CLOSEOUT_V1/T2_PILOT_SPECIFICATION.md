# T2 deterministic pilot specification

**Version:** V1 — 2026-12-14  
**Scope:** documentary closeout and read-only preflight only. No scientific execution.

Inputs: an integrity-verified autonomous root packet, frozen 12×64 selection, exact fixed-root source hashes, and a validated one-thread compute environment. Outputs: per-repeat component timing, root packet identifier/SHA, status, exception category, hardware/runtime receipt and aggregate summaries.

Preflight gates: 24,000 unique `(method,config,test_id)` attempts; 22,581 certified roots; all certified roots have finite `Mach`, `alpha`, `c_i`, `matching_y`, accepted fallback/parameterization and residual receipt; detailed packet counts reconcile with condensed tables; no duplicate IDs; no unexpected paths or symlinks; fixed-root adapter static guard passes.

Abort on any population mismatch, missing root field, hash drift, attempt to import the spectral solver, unavailable compute-node evidence or scientific-output drift. Current pilot authorization: **BLOCKED** until these gates pass.
