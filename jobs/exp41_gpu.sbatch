#!/bin/bash
#SBATCH --job-name=exp41
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# exp_41: run each line of $CMDFILE (a shell command, e.g. "python -m pytest tests/test_train_pg.py -q") in turn
# on one GPU, each in its own process:  sbatch --export=ALL,CMDFILE=jobs/exp41_tests.txt jobs/exp41_gpu.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) CMDFILE=$CMDFILE"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  echo "=== $line  ($(date +%T))"
  bash -c "$line" 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
  echo "=== rc=${PIPESTATUS[0]} ($(date +%T))"
done < "$CMDFILE"
echo "end=$(date)"
