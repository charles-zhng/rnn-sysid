#!/bin/bash
#SBATCH --job-name=exp55_tests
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
# exp_55: delay tests + the related existing tests on a GPU node (H100, matmul precision highest, as the library recordings).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) start=$(date)"
python -m pytest tests/test_exp55_delay.py tests/test_exp53_arm_scale.py tests/test_mn_codol.py tests/test_train_supervised.py tests/test_mn_env.py -q -p no:cacheprovider --tb=short 2>&1 | tail -60
echo "tests rc=${PIPESTATUS[0]} end=$(date)"
