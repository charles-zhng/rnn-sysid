#!/bin/bash
#SBATCH --job-name=exp58_cputest
#SBATCH --output=logs/exp58/%x_%j.out
#SBATCH --error=logs/exp58/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# exp_58: tests/test_ppo_vmap.py on CPU (correctness only; small configs). PYTEST_ARGS selects tests.
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu
echo "host=$(hostname) start=$(date)"
python -m pytest tests/test_ppo_vmap.py -s -q ${PYTEST_ARGS:-} --basetemp=${SCRATCH_DIR:-$PWD/scratch}/pytest_tmp/${SLURM_JOB_ID} 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "rc=${PIPESTATUS[0]} end=$(date)"
