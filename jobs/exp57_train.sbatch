#!/bin/bash
#SBATCH --job-name=exp57_train
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_rtx
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
# exp_57: task 2 networks with training-time sensory noise (line $SLURM_ARRAY_TASK_ID + 1 of $TASKFILE = python args).
#   sbatch --array=0-6 --export=ALL,TASKFILE=jobs/tasks_exp57_pilot_sl.txt jobs/exp57_train.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
echo "host=$(hostname) start=$(date) task=$SLURM_ARRAY_TASK_ID args=$ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "train rc=${PIPESTATUS[0]} end=$(date)"
