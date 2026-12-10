# Evaluation metrics

S5 is a conjunction of absolute phase-speed errors, stabilized relative phase-speed errors, and growth-rate error. S8 phase-aligns the predicted complex pressure, measures relative L2 pressure error and pressure/derivative overlaps on a reference-amplitude mask, and requires at least 32 mask points. Exact thresholds are documented in `06_MANIFESTS/SCIENTIFIC_DATA_AUDIT.md`.

`root_converged`, `s5_pass`, `modal_status`, `modal_pass`, and `joint_pass` are distinct fields. A numerically converged root may fail S5; a spectrally accurate root may lack a certified modal reconstruction; joint success requires both spectral and certified modal success.
