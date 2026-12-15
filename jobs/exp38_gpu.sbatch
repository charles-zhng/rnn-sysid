#!/bin/bash
#SBATCH --job-name=exp38_gpu
#SBATCH --output=logs/exp38/%x_%j.out
#SBATCH --error=logs/exp38/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
# exp_38: run a shell command line on one GPU from rl_simplicity_bias/:  sbatch jobs/exp38_gpu.sbatch 'python ...; python ...'
# Override partition/account/time on the sbatch command line.
cd .
source .venv/bin/activate
cd rl_simplicity_bias
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
export JAX_COMPILATION_CACHE_DIR=${SCRATCH_DIR:-$PWD/scratch}/jax_cache
# full float32 matmuls: the GPU default (TF32, relative error 3e-4) differs from the laptop and breaks the 1e-6 thresholds of raternn.measure
export JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
echo "cmd=$1"
bash -c "$1" 2>&1 | grep --line-buffered -v "^WARNING\|^I0000\|^E0000"
rc=${PIPESTATUS[0]}
echo "rc=$rc end=$(date)"
exit $rc
