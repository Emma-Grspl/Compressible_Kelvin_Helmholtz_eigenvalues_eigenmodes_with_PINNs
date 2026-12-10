# Computational performance

All final reported times are single-thread CPU measurements on Intel Xeon Gold 6248. Direct PINN timing is warm: checkpoints are preloaded and routing preassigned; reference scoring and loading are excluded. Its pooled mean is 11.3556 ms, of which 0.4058 ms is spectral and 10.9498 ms modal.

Pooled all-attempt means are 1.7072 s for PINN-seeded shooting and 19.5573 s for random shooting. Failed attempts are included. Comparable acceleration claims should use all-attempt means or aggregate compute per joint success and state the denominator. Cold-start, I/O, and model-loading speedups are not established.
