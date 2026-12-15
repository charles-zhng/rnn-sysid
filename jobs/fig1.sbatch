#!/bin/bash
#SBATCH --job-name=fig1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
# Figure 1 of the writeup (report/paper_figs/fig1.py; plots from saved files only).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu
echo "host=$(hostname) start=$(date)"
python report/paper_figs/fig1.py
echo "rc=$? end=$(date)"
