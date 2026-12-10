# N76 baseline_plus_modale — REF2000 extremes diagnostic

Reference: unchanged 2000 points; 3022 per-chart predictions, 1794 unique covered non-anchor points.

**Important:** the reported 11.06% and 44.73% extrema use **global-range normalized absolute error**, not |delta c|/|c_ref|. Tiny c_ref cannot inflate the reported thresholds.

| Component | REF2000 range | Max absolute difference | Max range-normalized | Point ID | Chart | M | alpha | reference | predicted | near zero? |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| cr | 0.530311641 | 0.0586620121 | 11.062% | 158 | C01 | 1.075 | 0.111005 | -6.83875969e-11 | 0.058662012 | True |
| ci | 0.184738997 | 0.0826286928 | 44.727% | 195 | C00 | 1.1 | 0.09 | 0.184991953 | 0.10236326 | False |

## Number of failures (per-chart predictions; not unique targets)

| Component | >5% (predictions) | Unique targets | Near-zero refs (<=1% span) | Ref source flagged V3/recovered | Other chart <5% both components (diagnostic only) |
|---|---:|---:|---:|---:|---:|
| cr | 50 | 46 | 16 | 8 | 28 |
| ci | 177 | 159 | 0 | 11 | 85 |

## Interpretation constraints

- For each max, inspect the absolute c error and the other charts covering that point. A globally normalized error >5% is a substantive absolute difference independently of the local reference magnitude.
- `other_chart_under_5pct_both_diagnostic_only` is an oracle diagnostic, not a proposed routing algorithm.
- This audit does not prove whether a point is on the correct physical branch: targeted strict classical verification is needed for ambiguous references.
- REF2000 is a fixed diagnostic grid, not a sealed independent test. No checkpoints or training configuration were altered.

