#!/bin/bash
#SBATCH --job-name=exp46_train
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
# exp_46: critic-as-baseline learner (codol-fs0.2-a2c-lam1) for 48e9 env steps; one training run per array task.
#   sbatch --array=0-15 --export=ALL,TASKFILE=jobs/tasks_exp46_lam1_48e9.txt jobs/exp46_train.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
echo "host=$(hostname) start=$(date) task=$SLURM_ARRAY_TASK_ID args=$ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python $ARGS
echo "train rc=$? end=$(date)"
