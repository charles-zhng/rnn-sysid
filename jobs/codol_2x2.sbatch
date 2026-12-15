#!/bin/bash
#SBATCH --job-name=codol_2x2
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# Task 2 distances, features and figures (report/codol_2x2.py), CPU:
#   export ARGS="--fs 0.1 --fs-seeds 0-15"; sbatch --export=ALL jobs/codol_2x2.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
echo "host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/ \+/ /g') start=$(date) ARGS=$ARGS"
python ${SCRIPT:-report/codol_2x2.py} $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "rc=${PIPESTATUS[0]} end=$(date)"
