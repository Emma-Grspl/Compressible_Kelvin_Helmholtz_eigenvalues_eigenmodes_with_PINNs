# F04 case selection audit

The original target IDs were inspected under the new router before any new curves were viewed.

| Original target | New expert | S5 | S8 | Joint | Consequence |
|---:|---|---:|---:|---:|---|
| 667 | PINN_09 | 1 | 1 | 1 | retains a joint-success role but is not the deterministic median case |
| 48 | PINN_02 | 1 | 1 | 1 | now passes jointly and no longer represents the difficult S8 case |
| 6 | PINN_01 | 0 | 0 | 0 | is no longer routed to the direct-pressure expert and fails jointly |

The historical deterministic rules were therefore reapplied to the new REFERENCE table before inference:

- target 252: nearest median `p_rel_l2` among non-PINN_02 joint successes; typical Riccati case;
- target 13: minimum `dp_overlap` among S5-pass modal failures; difficult Riccati case at M = 1;
- target 250: nearest median `p_rel_l2` among PINN_02 joint successes; direct-pressure case.

All checkpoint and FIX1 mode hashes passed. Targets 252 and 13 reproduced archived spectral and modal values exactly; target 250 differed by at most 2.98e-8 spectrally and 2.83e-8 in the recorded modal overlaps, within the historical tolerances. The same pressure-derived complex alignment factor was applied to pressure and physical derivative.
