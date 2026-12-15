#!/bin/bash
#SBATCH --job-name=exp53_tests
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
# exp_53: --arm-scale test + the existing codol / mn_env tests (defaults unchanged), on a GPU node.
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "host=$(hostname) start=$(date)"
python -m pytest tests/test_exp53_arm_scale.py tests/test_mn_codol.py tests/test_mn_env.py -q -p no:cacheprovider --tb=short 2>&1 | tail -60
echo "tests rc=${PIPESTATUS[0]} end=$(date)"
