#!/bin/bash
#SBATCH --job-name=exp48_cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
# exp_48 / figure 2, CPU: runs the python command in CMD, e.g.
#   sbatch --export=ALL,CMD="scripts/exp48_task1_push_sizes.py" jobs/exp48_cpu.sbatch
#   sbatch --export=ALL,CMD="report/paper_figs/fig2.py" jobs/exp48_cpu.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= MPLBACKEND=Agg
echo "host=$(hostname) start=$(date) CMD=$CMD"
python $CMD 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "rc=${PIPESTATUS[0]} end=$(date)"
