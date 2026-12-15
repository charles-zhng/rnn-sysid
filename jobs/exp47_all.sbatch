#!/bin/bash
#SBATCH --job-name=exp47_all
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h200
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# exp_47 in one job: unit test, all measurements (task 1 and task 2 in separate processes), collect, figures.
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
python -m pytest -q tests/test_exp47_summary.py
S=scripts/exp47_cocontraction_ckpt.py
F="grep -v ^WARNING\|^I0000\|^E0000"
python $S measure --task 1 --cells varbody-u300,varbody-sl --seeds 0-15 2>&1 | $F
python $S measure --task 2 --cells codol,codol-fs0.2,codol-fs0.2-clip0.1-12e9,codol-fs0.2-clip0.03-12e9 --seeds 0-15 2>&1 | $F
python $S measure --task 2 --cells codol-fs0.2-clip0.03-24e9,codol-fs0.2-clip0.1-24e9,codol-fs0.2-clip0.03-48e9,codol-sl --seeds 0-15 2>&1 | $F
python $S collect && python report/exp47_fig.py
echo "rc=$? end=$(date)"
