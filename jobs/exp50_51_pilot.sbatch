#!/bin/bash
#SBATCH --job-name=exp50_51_pilot
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
# exp_50 / exp_51 pilots: line ($SLURM_ARRAY_TASK_ID + 1) of $TASKFILE is a shell command (training runs with the
# full-length settings and a run-name tag _pilot, stopped by `timeout`; metrics.csv / stdout hold the early curve).
#   sbatch --array=0-4 --export=ALL,TASKFILE=jobs/tasks_exp50_51_pilot.txt jobs/exp50_51_pilot.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
echo "host=$(hostname) start=$(date) task=$SLURM_ARRAY_TASK_ID cmd=$CMD"
nvidia-smi --query-gpu=name,memory.total --format=csv
bash -c "$CMD" 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "end=$(date)"
