#!/bin/bash
#SBATCH --job-name=C00ID4_RPT
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C00_TARGET8_ID4_LOCAL_REVERIFY_V2_f9zAdT3F/logs/report_%j.out
#SBATCH --error=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C00_TARGET8_ID4_LOCAL_REVERIFY_V2_f9zAdT3F/logs/report_%j.err
set -euo pipefail
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C00_TARGET8_ID4_LOCAL_REVERIFY_V2_f9zAdT3F/code/c00_target8_id4_local_reverify_v2.py' --work '/lustre/fswork/projects/rech/fdb/usv13rn' --base '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/S4_AB_ANCHOR_DENSITY_V1/payload' --geometry '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C00_TARGET8_GEOMETRY_V1_WcqItEyY' --modal107 '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C01_NEW8_ID4_LOCAL_REVERIFY_V2_2nBVW5MM/04_MODAL_REFERENCE_INDEX_107_VERIFIED_V2.csv' --original '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C00_TARGET8_CLASSICAL_MODAL_V1_awLYdFz0' --out '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments/C00_TARGET8_ID4_LOCAL_REVERIFY_V2_f9zAdT3F' --stage report
