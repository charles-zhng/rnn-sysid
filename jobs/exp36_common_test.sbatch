#!/bin/bash
#SBATCH --job-name=exp36_ctest
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# exp_36 common test: sbatch jobs/exp36_common_test.sbatch [--params=FILE] <run_dir> ...
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
echo "host=$(hostname) start=$(date)"
python scripts/exp36_common_test.py "$@" 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "end=$(date)"
