#!/bin/bash
#SBATCH --job-name=exp53_push_split
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
python scripts/exp53_push_split.py 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "rc=${PIPESTATUS[0]} end=$(date)"
