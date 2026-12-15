#!/bin/bash
#SBATCH --job-name=exp52_measure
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
# exp_52 GPU stage (as jobs/exp51_measure.sbatch): for every cell in $CELLS and seed in $SEEDS (e.g. "0 1 2 3"):
# evaluation on the 256 fixed test reaches (codol_pilot_eval.py), 80 % checkpoint plateau, starting-weight check;
# then, unless MEASURE=0, codol_measure.py (matmul precision highest) on the cells.
#   sbatch --export=ALL,CELLS="a b",SEEDS="0 1 2 3",MEASURE=1 jobs/exp52_measure.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
CK=checkpoints/motornet/2link_muscle_mn/codol_reach
F="grep -v ^WARNING\|^I0000\|^E0000"
FAIL=0
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) cells=$CELLS seeds=$SEEDS measure=$MEASURE"
for c in $CELLS; do
  RUNS=$(for s in $SEEDS; do printf "%s " "$CK/2link_muscle_mn__gru64__${c}__s$s"; done)
  python scripts/codol_pilot_eval.py $RUNS 2>&1 | $F; rc=${PIPESTATUS[0]}; echo "$c eval rc=$rc"; [ $rc = 0 ] || FAIL=1
  python scripts/codol_plateau_ckpt.py $RUNS 2>&1 | $F; rc=${PIPESTATUS[0]}; echo "$c plateau rc=$rc"; [ $rc = 0 ] || FAIL=1
  python scripts/codol_2x2_check_init.py $RUNS 2>&1 | $F; rc=${PIPESTATUS[0]}; echo "$c init rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
done
if [ "${MEASURE:-1}" = 1 ]; then
  export JAX_DEFAULT_MATMUL_PRECISION=highest
  python scripts/codol_measure.py --cells $(echo $CELLS | tr ' ' ',') --seeds $(echo $SEEDS | tr ' ' ',') 2>&1 | $F
  rc=${PIPESTATUS[0]}; echo "measure rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
fi
echo "FAIL=$FAIL end=$(date)"
exit $FAIL
