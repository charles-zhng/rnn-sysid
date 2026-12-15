#!/bin/bash
#SBATCH --job-name=exp54_eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# exp_54, GPU evaluation of one cell (seeds 0, 1): codol_pilot_eval.py (256 fixed test reaches -> codol_eval.json),
# codol_plateau_ckpt.py (80 % checkpoint vs final), codol_2x2_check_init.py (starting weights), codol_ckpt_curve.py
# (reward at every checkpoint whose step is a multiple of EVERY -> codol_ckpt_curve.json), then codol_measure.py
# (matmul precision highest) into results/motornet/exp54/measure for the preliminary DSA positions.
#   sbatch --export=ALL,CELL=codol-fs0.2-eq48e9,EVERY=2002780160 --dependency=afterok:<train tasks> jobs/exp54_eval.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
CK=checkpoints/motornet/2link_muscle_mn/codol_reach
F="grep -v ^WARNING\|^I0000\|^E0000"
FAIL=0
RUNS="$CK/2link_muscle_mn__gru64__${CELL}__s0 $CK/2link_muscle_mn__gru64__${CELL}__s1"
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) cell=$CELL every=$EVERY"
python scripts/codol_pilot_eval.py $RUNS 2>&1 | $F; rc=${PIPESTATUS[0]}; echo "eval rc=$rc"; [ $rc = 0 ] || FAIL=1
python scripts/codol_plateau_ckpt.py $RUNS 2>&1 | $F; rc=${PIPESTATUS[0]}; echo "plateau rc=$rc"; [ $rc = 0 ] || FAIL=1
python scripts/codol_2x2_check_init.py $RUNS 2>&1 | $F; rc=${PIPESTATUS[0]}; echo "init rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
python scripts/codol_ckpt_curve.py $EVERY $RUNS 2>&1 | $F; rc=${PIPESTATUS[0]}; echo "curve rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
JAX_DEFAULT_MATMUL_PRECISION=highest python scripts/codol_measure.py --cells $CELL --seeds 0-1 \
  --out results/motornet/exp54/measure 2>&1 | $F
rc=${PIPESTATUS[0]}; echo "measure rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
echo "FAIL=$FAIL end=$(date)"
exit $FAIL
