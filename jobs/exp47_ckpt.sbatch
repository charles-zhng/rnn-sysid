#!/bin/bash
#SBATCH --job-name=exp47_ckpt
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# exp_47 (scripts/exp47_cocontraction_ckpt.py). ARGS = the script's arguments, e.g.
#   export ARGS="measure --task 2 --cells codol,codol-sl --seeds 0-15"; sbatch --export=ALL jobs/exp47_ckpt.sbatch
# TESTS=1 runs tests/test_exp47_summary.py first.
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) ARGS=$ARGS"
if [ "${TESTS:-0}" = "1" ]; then python -m pytest -q tests/test_exp47_summary.py; fi
python scripts/exp47_cocontraction_ckpt.py $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "rc=${PIPESTATUS[0]} end=$(date)"
