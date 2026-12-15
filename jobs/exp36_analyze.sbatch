#!/bin/bash
#SBATCH --job-name=exp36_analyze
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# exp_36 nearest-network analysis on CPU: sbatch --export=ALL,ARGS="--preset a --seeds 0-3 --suffix _pilot" jobs/exp36_analyze.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "host=$(hostname) start=$(date) args=$ARGS"
python report/analyze_exp36.py $ARGS
echo "rc=$? end=$(date)"
