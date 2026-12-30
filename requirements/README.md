# Active reproduction requirements

`cpu-canary-py311.txt` is the practical CPU configuration installed and tested
for the two read-only frozen canaries. It is not a reconstruction of either
historical training environment. Preserved historical specifications remain in
the regime-specific report and pipeline trees.


`metadata-ci.txt` is a separate pointer-safe test environment. It intentionally
does not install PyTorch or materialize checkpoints, figures or archive data.
The draft metadata-only workflow uses it; no public workflow run or green badge
is claimed until that workflow is pushed and observed under author approval.
