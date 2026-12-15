#!/bin/bash
#SBATCH --job-name=exp52_gpu
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
# exp_52: line ($SLURM_ARRAY_TASK_ID + 1) of $TASKFILE is a shell command (tests, coefficient measurement, or one
# training program); exits with its return code.
#   sbatch --array=0-1 --export=ALL,TASKFILE=jobs/tasks_exp52_measure.txt jobs/exp52_gpu.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
export TMPDIR=${SCRATCH_DIR:-$PWD/scratch}/pytest_tmp
mkdir -p $TMPDIR
CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
echo "host=$(hostname) start=$(date) task=$SLURM_ARRAY_TASK_ID cmd=$CMD"
nvidia-smi --query-gpu=name,memory.total --format=csv
bash -c "$CMD" 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
rc=${PIPESTATUS[0]}
echo "rc=$rc end=$(date)"
exit $rc
