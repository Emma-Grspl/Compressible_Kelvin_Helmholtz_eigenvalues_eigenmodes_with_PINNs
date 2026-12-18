# KH subsonic: one resumable job for 18,000 original PINN direct mode inferences

This version fixes V3's non-resumable `.incomplete` stage and removes the broken Slurm `afterok` chain. The staging root is **only on SCRATCH**. It compares all selected files to TAR content, reuses verified files after failure and never deletes the archive or historical results. It does not create 46,401 files on WORK. It uses exactly the 8 missing original atlas sources from the retained archive and the existing N720 seed1234 baseline in WORK. No retraining or shooting.

It submits one Slurm CPU job: stage/resume original 400 weights → smoke 9 original predictors → evaluate 9 × 2,000 direct PINN modes on common grid [-12,12] (241 points) → summarize. If one config fails, the finished configs remain saved. On retry it reuses them. If per-atlas SEALED_RESULTS.csv was omitted from the 26GB *retained* archive, inference compares the directly regenerated ci values against the already-audited P4 C1 frozen paired table (2,000 tests per configuration), rather than fabricating that CSV. Original charts and checkpoints are still required. It stops rather than inventing absent runtime code or checkpoint weights.

The actual Jean-Zay 26GB TAR and Slurm runtime cannot be tested from this environment; the program is fail-closed. Prior V3 stage failure reason was not supplied, so this is not a guaranteed fix of that *unknown* cause.

## Run
Mac:

```bash
scp "$HOME/Downloads/KH_SUB_P4_INFERENCE_REPRISE_V4.zip" jeanzay:~/
```

Jean Zay with same activated PyTorch environment:

```bash
unzip -n "$HOME/KH_SUB_P4_INFERENCE_REPRISE_V4.zip" -d "$HOME"
bash "$HOME/KH_SUB_P4_INFERENCE_REPRISE_V4/launch.sh"
```

The job ID is in `$WORK/KH_SUBSONIC/02_P4/P4_DIRECT_MODAL_COMMON_FINAL_V1_20261211/JOBS_INFERENCE_REPRISE_V4.txt`. Logs are `<JOB>.all_v4.{out,err}` in that output directory's `logs/` directory.
