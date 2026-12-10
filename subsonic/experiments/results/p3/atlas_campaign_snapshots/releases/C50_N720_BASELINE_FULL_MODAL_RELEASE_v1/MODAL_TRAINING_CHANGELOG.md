# C50/N720 from-scratch spectral + MODAL training

This is a NEW scientifically different protocol, not a reproduction of the
physics-only modal stages of the historical 48 chart runs.

- PRIMARY: random field; IDW ci fixed from accepted TRAIN; physics + mandatory
  supervised complex p and physical q on SAME 720 fixed globally known anchors.
- PREFIT: 3000 steps learning ci on accepted spectral TRAIN; field weights
  loaded ONLY from new PRIMARY, never from old campaign; no field optimisation.
- JOINT: field + ci both unfrozen, physics + spectral ci + supervised p/q.
- All 50 charts (including both N3) use PRIMARY -> PREFIT -> JOINT.
- Chart-specific historical architectures/optimisers/budgets retained.
- No TEST imported, no new (M,eta) supervision coordinates, no Gamma targets.
- Modal gauge: divide reference p and q by common classical complex p(0).
- q for pQscaled network = alpha*Q, not raw Q.
- New weights/sample-size choices: see configs/global/modal_supervision.json.
- The original C50_N720_BASELINE_FIXED_01 checkpoints MUST NOT be used to
  initialise these new runs. They are omitted from this release entirely.
