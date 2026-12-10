# KH Supersonic N76: baseline modal evaluation + copy-only freeze (V1)

**Purpose**: measure modal error for all 12 existing spectral-only N76 baseline models at the 76 paired classical spectral/modal training anchors, then freeze all relevant experimental code/config/assets/checkpoints/results/REF2000 provenance into `$WORK/KH_SUP_REF2000_V1/experiments/baseline`.

* No re-training, no edits to original frozen sources, no checkpoint loading from untrusted parties, no historical sealed test opening.
* The strict trainer SHA256 is `03a10f13c77fbdb18487eddd56a639ccfc1cf4cb919d686e67b2de4f43d216b9`.
* Modal input `modal_nominal` NPZ: arrays for `y`, complex `p`, and `kappa/q` (or `gamma`). The preflight *reads all 76 arrays* and prints sample schema keys. It fails rather than fabricating modes if the actual NPZ format is different.
* For each chart anchor, predict `[kappa,q,logamp]` using the saved actual model checkpoint. Reconstruct pressure by integrating `q`, remove global complex phase+scale by least squares, compare pressure on `|y|<=20` and `<=40` and pressure-supported `|y|<=40`, plus kappa/q NRMSE and logamp RMSE. Report all 152 uses and 76 distinct anchored coordinates (not an independent modal generalization test).
* Modal comparison uses the model's own mapping scale and the historical `y_to_xi` function, checking domain limits and source SHA256.
* Modal audit Slurm array must use `--array='0-11%4'`, and one chart per task. Only run summarize after **all 12 jobs COMPLETED 0:0**.
* The freeze includes all baseline results, its spectral/modal audits, the full 76 classical modal NPZ and 2000 REF2000 audit, original 12 configs/datasets, working repo `src`/`scripts/pinn_supersonic` code snapshots, V2 production, V3 recovery, P1/P2/P3 snapshots/data, detailed SHA256 manifest.
* Important: complete source folders may use substantial Lustre space/inodes. **Run freeze `--preflight` first and inspect copied totals/quota**, then start the CPU freeze job. The script copies; never moves/deletes/hardlinks. It validates source vs copied SHA256 for each file, creates `FROZEN_OK.json`, and removes write bits from copies. A partially successful job leaves `.baseline_stage_*` under `experiments/`, NOT a falsely completed `baseline`.
* No claim that `REF2000` is a wholly held-out final test: atlas geometry and train design used earlier reference information. The legacy trainer test remains sealed. Global master N76 labels do not coincide with chart-local training labels.

Python 3.11, numpy, pandas, torch and the existing repo's model code are required on Jean Zay. Nothing in this kit is configured to query external systems.
