#!/bin/bash
#SBATCH --job-name=exp57_trainpk
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_rtx
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
# exp_57: several task lines of $TASKFILE (LINES = space-separated 0-based indices) as parallel processes on one GPU.
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
echo "host=$(hostname) start=$(date) lines=$LINES"
nvidia-smi --query-gpu=name,memory.total --format=csv
for i in $LINES; do
  ARGS=$(sed -n "$((i + 1))p" "$TASKFILE")
  ( python $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000" > logs/exp57_trainpk_${SLURM_JOB_ID}_line$i.log; echo "line $i rc=${PIPESTATUS[0]} $(date)" ) &
done
wait
echo "all done $(date)"
