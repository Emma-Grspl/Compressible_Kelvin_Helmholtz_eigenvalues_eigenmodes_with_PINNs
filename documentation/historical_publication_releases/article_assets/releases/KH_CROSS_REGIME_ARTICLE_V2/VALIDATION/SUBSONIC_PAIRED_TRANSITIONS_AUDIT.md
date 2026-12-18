# Subsonic paired-transitions audit

## Result

The canonical files were joined on the exact key `(budget, seed, test_id)`. Each file contains 18,000 rows and 18,000 unique keys; the key sets are identical, with zero duplicates and zero unmatched rows.

| Outcome | Count |
|---|---:|
| Both succeed | 17,878 |
| Direct only | 0 |
| PINN-seeded shooting only | 113 |
| Neither | 9 |
| Net gain | +113 |

Checks: `both + direct_only = 17,878`, `both + hybrid_only = 17,991`, total `18,000`, and `hybrid_only - direct_only = 113`. All pass. The V1 derived `category` field was not used because it is inconsistent with the two canonical joint-success indicators. No historical scientific data were edited.

Sources: `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/PINN_DIRECT_FROZEN_BY_POINT.csv` (SHA-256 `a5e750df38af5a13ba21f47a5f811dad0e3d14fbe48204963c43b339291587e7`) and `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/PINN_SEEDED_SHOOTING_BY_POINT.csv` (SHA-256 `e7fc9f68dc42b50667dea956c3b2f9679d9a05a9865eb7c8040ce06b325c4e6c`).
