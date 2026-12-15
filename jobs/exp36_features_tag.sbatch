#!/bin/bash
#SBATCH --job-name=exp36_feat_tag
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
# exp_36 features for an additional (tagged) set, run stage only; `collect` (features.csv etc.) is NOT rerun:
# export ARGS="--regimes varbody --tag _t4u300mb32_6e9"; sbatch --export=ALL jobs/exp36_features_tag.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) ARGS=$ARGS"
python scripts/exp36_features.py run $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "rc=${PIPESTATUS[0]} end=$(date)"
