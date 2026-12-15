#!/bin/bash
#SBATCH --job-name=arm_tasks
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_rtx
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --exclude=holygpu7c2313
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
# Task-list array: line ($SLURM_ARRAY_TASK_ID + 1) of $TASKFILE holds the python arguments.
# sbatch --array=0-$((N-1)) --export=ALL,TASKFILE=jobs/tasks_x.txt jobs/arm_tasks.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
echo "host=$(hostname) start=$(date) task=$SLURM_ARRAY_TASK_ID args=$ARGS"
python $ARGS
echo "end=$(date)"
