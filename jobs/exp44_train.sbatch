#!/bin/bash
#SBATCH --job-name=exp44
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu_h200
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:30:00
# exp_44 PPO clip plateau: line ($SLURM_ARRAY_TASK_ID + 1) of $TASKFILE holds the python arguments (one training run).
#   sbatch --array=0-3 --export=ALL,TASKFILE=jobs/tasks_exp44_pilot_24e9.txt --time=08:00:00 jobs/exp44_train.sbatch
# The same task file may be submitted to several partitions (each submission names one partition, overridable with
# -p/-A): the first copy of a run to start takes a lock (atomic mkdir) and any later copy exits without training.
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
LOCK=${SCRATCH_DIR:-$PWD/scratch}/exp44_locks/$(echo "$ARGS" | sed -E 's/.*--regime-suffix=(\S+).*--seed ([0-9]+).*/\1_s\2/')
if ! mkdir "$LOCK" 2>/dev/null; then echo "lock $LOCK held by $(cat $LOCK/job 2>/dev/null); exiting"; exit 0; fi
echo "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} $(hostname) $(date)" > "$LOCK/job"
echo "host=$(hostname) start=$(date) task=$SLURM_ARRAY_TASK_ID args=$ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "train rc=${PIPESTATUS[0]} end=$(date)"
