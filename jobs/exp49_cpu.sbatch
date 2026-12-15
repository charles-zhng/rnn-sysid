#!/bin/bash
#SBATCH --job-name=exp49_cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
# exp_49 summary + figure (numpy / matplotlib only). CMD overrides the default commands.
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu
echo "host=$(hostname) start=$(date)"
if [ -n "$CMD" ]; then eval "$CMD"; else
  python scripts/exp49_clip_where.py summarize && python report/paper_figs/fig4_clipping_where.py
fi
echo "rc=$? end=$(date)"
