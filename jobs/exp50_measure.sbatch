#!/bin/bash
#SBATCH --job-name=exp50_measure
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
# exp_50, GPU stage for the new cells (16 seeds each), in order: evaluation on the 256 fixed test reaches
# (codol_pilot_eval.py), 80 % checkpoint plateau, starting-weight check (as codol_2x2_eval.sbatch); measurements
# (codol_measure.py, matmul precision highest, as codol_measure.sbatch); then the GPU stage of the
# positions along training (report/codol_ladder_checkpoints.py --set exp50 --stage gpu: 6 checkpoints x 16 seeds x 2 cells)
#   sbatch --dependency=afterok:<training job> jobs/exp50_measure.sbatch
# Exits non-zero if any stage fails (so jobs/exp50_summary_cpu.sbatch with afterok does not start).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
CELLS="codol-fs0.2-pgcritic codol-fs0.2-a2c-lam1-lr1e-3-48e9"
CK=checkpoints/motornet/2link_muscle_mn/codol_reach
F="grep -v ^WARNING\|^I0000\|^E0000"
FAIL=0
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) cells=$CELLS"
for c in $CELLS; do
  RUNS=$(for s in $(seq 0 15); do printf "%s " "$CK/2link_muscle_mn__gru64__${c}__s$s"; done)
  python scripts/codol_pilot_eval.py $RUNS 2>&1 | $F; rc=${PIPESTATUS[0]}; echo "$c eval rc=$rc"; [ $rc = 0 ] || FAIL=1
  python scripts/codol_plateau_ckpt.py $RUNS 2>&1 | $F; rc=${PIPESTATUS[0]}; echo "$c plateau rc=$rc"; [ $rc = 0 ] || FAIL=1
  python scripts/codol_2x2_check_init.py $RUNS 2>&1 | $F; rc=${PIPESTATUS[0]}; echo "$c init rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
done
export JAX_DEFAULT_MATMUL_PRECISION=highest
python scripts/codol_measure.py --cells $(echo $CELLS | tr ' ' ',') --seeds 0-15 2>&1 | $F
rc=${PIPESTATUS[0]}; echo "measure rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
python report/codol_ladder_checkpoints.py --set exp50 --stage gpu 2>&1 | $F
rc=${PIPESTATUS[0]}; echo "checkpoints rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
echo "FAIL=$FAIL end=$(date)"
exit $FAIL
