#!/bin/bash
#SBATCH --job-name=pytest_cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
# Runs pytest on $TESTS (space-separated paths) on CPU: sbatch --export=ALL,TESTS=tests/test_mn_arm.py jobs/pytest_cpu.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu
echo "host=$(hostname) start=$(date) tests=$TESTS"
python -m pytest $TESTS -q -p no:cacheprovider --tb=short 2>&1 | tail -80
echo "tests rc=${PIPESTATUS[0]} end=$(date)"
