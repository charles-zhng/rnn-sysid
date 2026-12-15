#!/bin/bash
#SBATCH --job-name=codol_pm
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:15:00
# exp_39 (task 2 on the point mass): line ($SLURM_ARRAY_TASK_ID + 1) of $TASKFILE holds the python arguments.
#   export TASKFILE=jobs/tasks_codol_pm_pilot.txt; sbatch --array=0-3 --export=ALL jobs/codol_pm.sbatch
# Partition / account / time can be overridden on the sbatch command line (one partition per submission).
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
echo "host=$(hostname) start=$(date) task=$SLURM_ARRAY_TASK_ID args=$ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "train rc=${PIPESTATUS[0]} end=$(date)"
