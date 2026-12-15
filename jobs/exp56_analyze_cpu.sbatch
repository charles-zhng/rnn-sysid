#!/bin/bash
#SBATCH --job-name=exp56_analyze
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# exp_56: performance table, Figure 2A / 2B tests with retrained networks (CPU; computes signatures of new recordings),
# then the figure report/paper_figs/fig2_retrained.py if present (FIG=1).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
F="grep -v ^WARNING\|^I0000\|^E0000"
echo "host=$(hostname) start=$(date)"
python scripts/exp56_fig2_retrained.py analyze 2>&1 | $F
echo "analyze rc=${PIPESTATUS[0]} $(date)"
if [ "${FIG:-0}" = "1" ]; then
  python report/paper_figs/fig2_retrained.py 2>&1 | $F
  echo "fig rc=${PIPESTATUS[0]} $(date)"
fi
