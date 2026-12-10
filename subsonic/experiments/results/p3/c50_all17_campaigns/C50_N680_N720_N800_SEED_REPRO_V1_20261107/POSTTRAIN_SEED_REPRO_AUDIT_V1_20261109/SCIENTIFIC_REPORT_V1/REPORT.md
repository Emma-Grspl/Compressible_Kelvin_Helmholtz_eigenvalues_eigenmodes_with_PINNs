# C50/N680, N720, N800 — Three-seed reproducibility

All nine models were tested on the same previously examined TEST2000.
Three seeds TOTAL: historical 1234, new from-scratch 2345 and 3456.
Six threshold criteria evaluated on SAME selected chart/prediction.
99% requires >=1980/2000 successes in a seed.

| Budget | successes (seed1234,2345,3456) | mean (%) | sd (pp) | min (%) | all >=99% |
|---|---|---:|---:|---:|---|
| N680 | 1984, 1984, 1984 | 99.2000 | 0.0000 | 99.2000 | YES |
| N720 | 1984, 1987, 1988 | 99.3167 | 0.1041 | 99.2000 | YES |
| N800 | 1991, 1989, 1987 | 99.4500 | 0.1000 | 99.3500 | YES |

## Interpretation
A three-seed estimate quantifies observed initialization sensitivity, not universal reproducibility.
The TEST2000 was previously examined; the report is a controlled common-benchmark comparison.
Training time is excluded from PINN inference comparisons; no shooting is run here.
All source checkpoints/configs/evaluations remain unchanged.
