# Article-to-source map

| Article element | Canonical evidence | Code or adapter | Status |
|---|---|---|---|
| P0 TRAIN720 and TEST2000 | `data/classical/train`, `data/classical/test` | `src/classical` | SHA-verified |
| P0 convergence/continuity | `results/uncertainty/jean_zay_final_run` | frozen HPC scripts in `scripts/reproduce/hpc_originals` | Frozen evidence |
| P1 five seeds | `models/p1_best`, `results/p1` | `src/pinn/reconstruction` | Checkpoint SHA-verified |
| P2 physics-only/hybrid | `models/p2_best`, `results/p2` | `src/pinn/reconstruction` | Checkpoint SHA-verified |
| P1/P2 modal audit | `P12_BEST_MODAL_INDEPENDENT_115.csv` in `results/uncertainty` | frozen V2 validator beside the table | 115 rows verified |
| P3 C50/N720 | baseline release under `results/p3`; weights under `models/p3_atlas` | `src/atlas/paths.py` | 50 weights; 1,984/2,000 verified |
| P3 sealed TEST2000 references | `data/p3/sealed_test2000_v1` | `src/atlas/paths.py`; `scripts/verify/compare_p0_p3_references.py` | 4,005 files SHA-verified; 12,000 common fields exactly equal to mapped P0 sources |
| P4 comparison | `results/p4` and V3 tables under `results/uncertainty` | frozen evaluation snapshots | 42,000 rows; 834 rescored; 21 configs |
| Figures and manuscript tables | `figures`, `tables` | `scripts/generate_figures`, `scripts/generate_tables` | `PENDING_GENERATION` |

This map identifies existing evidence; it does not claim that local file opening
reproduces the numerical study. HPC reruns and checkpoint inference require the
reconstructed PyTorch environment. The P3 sealed profiles are available
locally, but their augmented schema remains distinct from the P0 schema.
