N160 HYBRID — READ-ONLY FAILURE / ANCHOR GEOMETRY AUDIT V1

SOURCE POINTWISE: /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_N160_REPLACEMENT_V3_20261129/results/MODAL_S8_N160_COMPARE_V1/N160_HYBRID_S5_MODAL_POINTWISE_2000.csv
SOURCE POINTWISE SHA256: e694e58ee8ef7a5a02ce9da1e2e30681a333e318faf5ec272b53067a185c8684
SOURCE N160 MANIFEST: /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_N160_REPLACEMENT_V3_20261129/MANIFEST_N160_JOINT.json
SOURCE HISTORICAL N120 TASKS: /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4AB_N120_N125_N127_SEEDROBUST_V1_1_20261113/experiments/N120_S1_R1/TASKS.json
REF2000: development set (NOT independent validation)
MODAL: provisional S8 common-grid/mask, NOT certified canonical S8

Global: JOINT_PASS=1839 SPECTRAL_ONLY=133 MODAL_ONLY=8 BOTH=4 UNASSESSED=16.
S5 fails total=144; 7 of those have unassessed modes.
Produced full anchors=160; actively used unique anchors=152.
N160 upgrades actively used only for PINN_07 and PINN_06, not PINN_01.
H2 PINN_02: H2 children verified: A=12, B=14, 6 shared, union 20

Files:
 - BY_PINN.csv and BY_PINN.md: the complete exact table for 17 parents.
 - ANCHOR_COVERAGE.csv: per-parent 2D coverage, nearest-anchor errors,
   proportion of spectral failures outside convex hull of active anchors.
 - ANCHORS_ACTIVE.csv: complete (Mach,alpha,cr,ci) anchor rows actually used.
 - ALL_POINTS_GEOMETRY.csv: each of 2000 points with nearest anchor and geometry.
 - FAILURES_GEOMETRY.csv: all 161 non-JOINT_PASS cases, including 16 unknown modes.
 - SPATIAL_BINS_4x4.csv: 4x4 grid per chart with anchors vs errors.
 - SPATIAL_PRIORITY.csv: failed chart bins ordered by failure count / zero-anchor flag.
 - PINN_XX_ANCHORS_ERRORS.png: optional diagnostic overlay figures.

Normalized nearest-anchor distance = sqrt((deltaMach/chartMachWidth)^2 +
                                       (deltaAlpha/chartAlphaWidth)^2).
Inside convex hull means geometric interpolation w.r.t active anchor coordinates,
not physical branch certification. The 4x4 spatial priority is descriptive,
not proof of which anchor will improve a PINN. REF2000 point labels are never
used as training anchors by this audit.
No classical solve, no shooting, no inference, no training, no checkpoint promotion.
