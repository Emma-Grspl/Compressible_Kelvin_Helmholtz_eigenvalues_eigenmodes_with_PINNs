#!/bin/bash
#SBATCH --job-name=S4B_TR3
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH --output=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_blumen_local_trace_v1_0hc3efV7/logs/targeted_%j.out
#SBATCH --error=/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_blumen_local_trace_v1_0hc3efV7/logs/targeted_%j.err
module purge
module load pytorch-gpu/py3/2.1.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -B '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_blumen_local_trace_v1_0hc3efV7/code/s4ab_blumen_local_trace_v1.py' --stage run --work '/lustre/fswork/projects/rech/fdb/usv13rn' --previous '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_blumen_branch_11_v2_5T0UD9wf' --output '/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/s4ab_blumen_local_trace_v1_0hc3efV7'
RC=$?
echo PYTHON_EXIT_CODE=$RC
exit $RC
