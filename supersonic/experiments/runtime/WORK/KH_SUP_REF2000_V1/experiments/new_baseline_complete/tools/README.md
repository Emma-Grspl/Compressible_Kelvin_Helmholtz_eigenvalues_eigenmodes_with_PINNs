# Freeze stage3 `new_baseline_complete`

Copies the complete stage3 source directory to `experiments/new_baseline_complete_frozen` without mutating it or either frozen baseline. Copies REF2000 table and frozen B manifest for local verification, records all file hashes and marks files read-only. Requires 14 trained experts, 85 unique spectral+modal index coordinates, 9 numerical-ready classical eigenpairs, 2000/2000 geometric REF2000 coverage, 1989/1989 nontraining coverage, 12 old checkpoint hashes unchanged. **Does not require stage4 spectral error thresholds.**

The stage3 freeze holds all stage3 artifacts and the minimal upstream reference; the full historical A/B campaigns remain in their own archived directories. Preflight does not create destination. Incomplete copies remain in a hidden staged directory for manual investigation and no original is deleted.

Commands are in the conversation response. `python -B freeze_stage3_v1.py --stage3 ... --frozen-b ... --out ... --preflight|--freeze|--verify`.
