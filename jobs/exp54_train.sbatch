#!/bin/bash
#SBATCH --job-name=exp54_train
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=13:00:00
# exp_54 equal-settings ladder: line ($SLURM_ARRAY_TASK_ID + 1) of $TASKFILE holds the python arguments (one training
# program: one brax seed, or 2 vmapped train_pg seeds).
#   sbatch --array=2-7 --export=ALL,TASKFILE=jobs/tasks_exp54_train.txt jobs/exp54_train.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
echo "host=$(hostname) start=$(date) task=$SLURM_ARRAY_TASK_ID args=$ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
rc=${PIPESTATUS[0]}
echo "train rc=$rc end=$(date)"
exit $rc
