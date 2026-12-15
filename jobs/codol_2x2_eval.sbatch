#!/bin/bash
#SBATCH --job-name=c2x2_eval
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
# Two-by-two cells on task 2: evaluation (codol_pilot_eval), checkpoint plateau check, starting-weight check.
#   export RUNS="checkpoints/.../run_a checkpoints/.../run_b"; sbatch --export=ALL jobs/codol_2x2_eval.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) RUNS=$RUNS"
python scripts/codol_pilot_eval.py $RUNS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "eval rc=${PIPESTATUS[0]}"
python scripts/codol_plateau_ckpt.py $RUNS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "plateau rc=${PIPESTATUS[0]}"
python scripts/codol_2x2_check_init.py $RUNS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "init rc=${PIPESTATUS[0]} end=$(date)"
