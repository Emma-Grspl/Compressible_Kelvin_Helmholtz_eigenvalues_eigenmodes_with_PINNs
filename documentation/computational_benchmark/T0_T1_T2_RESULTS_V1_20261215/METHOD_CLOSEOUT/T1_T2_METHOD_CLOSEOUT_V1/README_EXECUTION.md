# Read-only preflight execution

No command below performs inference, shooting, reconstruction, training or scheduling.

## Mac

```bash
python3 MAC_READONLY_PREFLIGHT_V2.py \
  --repo-root /Users/emma.grospellier/Documents/ARTICLE_KH \
  --sup-wrapper /ABSENT/UNTIL_RECOVERED/kh_nearest_shooting_v2.py
```

The current expected result is partial/blocked for the wrapper and T2 packet. The script prints JSON to stdout and does not write into the repository.

## Jean Zay

Supply all roots explicitly; the script never infers a project root:

```bash
bash JEAN_ZAY_READONLY_PREFLIGHT_V2.sh \
  --repo-root /lustre/fswork/projects/rech/fdb/usv13rn/ARTICLE_KH \
  --sup-wrapper /lustre/fshomisc/scratch/fdb/commun/KH_PINN_SUPERSONIC/benchmarks/shooting/PIPELINE/kh_nearest_shooting_v2.py \
  --hybrid-root /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC/02_P4/KH_SUB_P4_PINN_TRF_MODAL_V1_20261210/SPECTRAL \
  --random-root /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC/02_P4/KH_SUB_P4_RANDOM_LOG_TRF_V1_20261210
```

Optional bounded search:

```bash
bash JEAN_ZAY_T2_TARGETED_SEARCH_READONLY.sh \
  --hybrid-root /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC/02_P4/KH_SUB_P4_PINN_TRF_MODAL_V1_20261210/SPECTRAL \
  --random-root /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC/02_P4/KH_SUB_P4_RANDOM_LOG_TRF_V1_20261210
```

Run on login only for file presence/hash inventory. Do not interpret that host as the future compute node. A later compute-node preflight and any pilot require separate authorization.
