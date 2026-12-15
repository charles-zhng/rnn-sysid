#!/bin/bash
#SBATCH --job-name=codol_sets
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:30:00
# Codol-task 16-seed sets: line ($SLURM_ARRAY_TASK_ID + 1) of $TASKFILE holds the python arguments (one training run).
#   sbatch --array=0-39%8 --export=ALL,TASKFILE=jobs/tasks_codol_sets.txt jobs/codol_sets.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
echo "host=$(hostname) start=$(date) task=$SLURM_ARRAY_TASK_ID args=$ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "train rc=${PIPESTATUS[0]} end=$(date)"
