#!/bin/bash
#SBATCH --job-name=exp57_analyze
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
# exp_57 CPU stages: STAGE=levels (reward-cost table of the pilot, level choice) or STAGE=analyze (summary + figure;
# LEVELS=a,b,c RLSUF=-ent4x or empty).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
echo "host=$(hostname) start=$(date) stage=$STAGE"
S=scripts/exp57_sensory_noise.py
F="grep -v ^WARNING\|^I0000\|^E0000"
if [ "$STAGE" = "levels" ]; then
  python $S levels 2>&1 | $F
  echo "levels rc=${PIPESTATUS[0]} $(date)"
fi
if [ "$STAGE" = "analyze" ]; then
  python $S analyze --levels $LEVELS --rl-suffix "$RLSUF" 2>&1 | $F
  rc=${PIPESTATUS[0]}; echo "analyze rc=$rc $(date)"
  [ $rc -eq 0 ] || exit 1
  python report/paper_figs/fig3_sensory_noise.py 2>&1 | $F
  echo "figure rc=${PIPESTATUS[0]} $(date)"
fi
