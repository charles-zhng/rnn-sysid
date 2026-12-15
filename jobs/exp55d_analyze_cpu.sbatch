#!/bin/bash
#SBATCH --job-name=exp55d_analyze
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
# exp_55 round 4: round / alignment tests and the analysis of r4_fig2nd and r4_newnd on CPU (signatures cached).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
F="grep -v ^WARNING\|^I0000\|^E0000"
python -m pytest tests/test_exp55_delay.py -q -p no:cacheprovider -k "round or aligned" 2>&1 | tail -5
for r in r4_fig2nd r4_newnd; do
  echo "######## analyze $r"
  python scripts/exp55_delay.py analyze --round $r 2>&1 | $F
  echo "analyze $r rc=${PIPESTATUS[0]} $(date)"
done
