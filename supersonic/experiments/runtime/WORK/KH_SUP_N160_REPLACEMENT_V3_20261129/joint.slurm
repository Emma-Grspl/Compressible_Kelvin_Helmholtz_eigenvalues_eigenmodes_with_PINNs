#!/bin/bash
#SBATCH --job-name=KH_N160_JOINT
#SBATCH --partition=gpu_p13
#SBATCH --account=fdb@v100
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --qos=qos_gpu-t3
#SBATCH --time=20:00:00
set -euo pipefail
: "${KH_N160_STAGE:?Set KH_N160_STAGE=pilot or train}"
case "$KH_N160_STAGE" in pilot|train);; *) echo 'invalid stage' >&2; exit 2;; esac
PARENT=$(python3 -c 'import json,sys; a=json.load(open(sys.argv[1])); print(a["task_order"][int(sys.argv[2])])' "/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_N160_REPLACEMENT_V3_20261129/MANIFEST_N160_JOINT.json" "${SLURM_ARRAY_TASK_ID:?missing ID}")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1
cd "${WORK:?Missing WORK}/KH_SUP_REF2000_V1"
srun --ntasks=1 python3 -B "$HOME/kh_sup_n160_joint_v5.py" --stage "$KH_N160_STAGE" --out "/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_N160_REPLACEMENT_V3_20261129" --parent "$PARENT"
