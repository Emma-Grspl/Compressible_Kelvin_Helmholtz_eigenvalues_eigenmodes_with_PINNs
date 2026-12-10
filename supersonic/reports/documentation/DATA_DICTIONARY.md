# Data dictionary

Core coordinate columns are `target_id`, `Mach`, `alpha`, and routed `parent`. Spectral quantities are `cr`, `ci`, and growth rate `omega_i=alpha*ci`; `_ref`, `_pred`, `_abs_error`, and `_relative_error` suffixes identify role. S5 is `s5_pass`.

Modal quantities are phase-aligned `p_rel_l2`, `p_overlap`, `dp_overlap`, `mask_n`, `modal_status`, and `modal_pass`. `joint_pass` is the conjunction of spectral and modal success. Shooting adds initialization, convergence, residual, optimizer/integration counts, and timing components. Direct timing uses `frozen_*` statuses to prove score reproduction.

Join direct results to FIX1 by `target_id` and verify `Mach,alpha,parent`. Join shooting configurations by `target_id,configuration`; atlas is null for random methods. Do not join only on floating-point coordinates when stable IDs exist.
