#!/bin/bash
#SBATCH --job-name=exp40
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
# exp_40 generic GPU job: export ARGS="-m rnn_sysid.train_penalty ..."; sbatch --export=ALL jobs/exp40_gpu.sbatch
# (override partition/account/time on the sbatch command line)
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
if [ -n "$PRECISION" ]; then export JAX_DEFAULT_MATMUL_PRECISION=$PRECISION; fi
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) ARGS=$ARGS"
python $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "rc=${PIPESTATUS[0]} end=$(date)"
