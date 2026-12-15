#!/bin/bash
#SBATCH --job-name=exp36_feat
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu_test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
# exp_36 stage 3a features: export ARGS="--regimes base,base-sl --seeds 0"; sbatch --export=ALL jobs/exp36_features.sbatch
# (partition can be overridden on the command line with -p / -A)
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) ARGS=$ARGS"
python scripts/exp36_features.py run $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
rc1=${PIPESTATUS[0]}
python scripts/exp36_features.py collect 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "rc=$rc1 rc_collect=${PIPESTATUS[0]} end=$(date)"
