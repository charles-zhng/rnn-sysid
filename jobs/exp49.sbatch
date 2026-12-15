#!/bin/bash
#SBATCH --job-name=exp49
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# exp_49 (scripts/exp49_clip_where.py). TESTS=1 runs tests/test_exp49_clip_where.py first; ARGS = the script's
# arguments, e.g. export ARGS="run --cells codol-fs0.2-clip0.3"; sbatch --export=ALL jobs/exp49.sbatch
# Same environment variables as the training jobs (jobs/exp42_train.sbatch): no matmul-precision override.
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) ARGS=$ARGS"
if [ "${TESTS:-0}" = "1" ]; then python -m pytest -q tests/test_exp49_clip_where.py; fi
if [ -n "$ARGS" ]; then
  python scripts/exp49_clip_where.py $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
  echo "rc=${PIPESTATUS[0]}"
fi
echo "end=$(date)"
