#!/bin/bash
#SBATCH --job-name=codol_measure
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# Task 2 measurements (scripts/codol_measure.py):
#   export ARGS="--cells codol-sl,codol-pinit --seeds 0-15"; sbatch --export=ALL jobs/codol_measure.sbatch
# PRECISION=default leaves JAX's default float32 matmul precision (TF32 on H100/H200); otherwise "highest".
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
if [ "${PRECISION:-highest}" != "default" ]; then export JAX_DEFAULT_MATMUL_PRECISION=${PRECISION:-highest}; fi
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) ARGS=$ARGS PRECISION=${PRECISION:-highest}"
python scripts/codol_measure.py $ARGS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "rc=${PIPESTATUS[0]} end=$(date)"
