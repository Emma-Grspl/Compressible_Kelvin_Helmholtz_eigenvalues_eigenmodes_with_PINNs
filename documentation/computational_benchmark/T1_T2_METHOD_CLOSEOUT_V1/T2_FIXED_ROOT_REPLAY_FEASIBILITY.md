# T2 fixed-root replay feasibility

**Version:** V1 — 2026-12-14  
**Scope:** documentary closeout and read-only preflight only. No scientific execution.

The restored function `reconstruct_one(root)` is suitable in principle: it rejects uncertified roots, requires `c_r=0`, reads `Mach`, `alpha`, `c_i` and `matching_y`, executes nominal and strict fixed-root reconstructions, interpolates the physical central region to 241 points and evaluates eight numerical C1 checks. It does not call the spectral optimizer.

However, the local condensed tables lack `matching_y` and the accepted root receipt. Creating these fields from current defaults would be an unverified reconstruction of provenance. Therefore exact replay is **BLOCKED** locally.

An admissible replay adapter must accept an immutable JSONL packet, verify source and per-record schema/hashes, call only `reconstruct_one` or a proven equivalent, and include a static guard forbidding imports/calls to `solve`, `root_once`, `least_squares`, shooting drivers, optimizer entry points or reference-based branch selection. TEST references and scientific scoring remain outside the modal timer.

Recovery of raw packets, not spectral recomputation, is the next action. If remote packets are absent, T2 remains blocked; this mission does not authorize reconstruction by new shooting.
