#!/bin/bash
#SBATCH --job-name=exp57_fig
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
cd .
source .venv/bin/activate
JAX_PLATFORMS=cpu python report/paper_figs/fig3_sensory_noise.py
echo "figure rc=$?"
