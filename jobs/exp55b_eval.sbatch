#!/bin/bash
#SBATCH --job-name=exp55b_eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# exp_55 round 2: training check (256 fixed test reaches + 80 % checkpoint) of the run directories whose names match
# the glob patterns in $RUNS (space-separated, relative to the codol_reach checkpoint folder), each with its own delay.
#   sbatch --export=ALL,RUNS="*codol-d3-ent2x__s10[016] ..." jobs/exp55b_eval.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest JAX_PLATFORMS=cuda
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
CK=checkpoints/motornet/2link_muscle_mn/codol_reach
DIRS=""
for p in $RUNS; do for d in $CK/$p; do [ -f $d/params_final.pkl ] && DIRS="$DIRS $d"; done; done
echo "runs:$DIRS"
F="grep -v ^WARNING\|^I0000\|^E0000"
python scripts/codol_pilot_eval.py $DIRS 2>&1 | $F
python scripts/codol_plateau_ckpt.py $DIRS 2>&1 | $F
echo "rc=${PIPESTATUS[0]} end=$(date)"
