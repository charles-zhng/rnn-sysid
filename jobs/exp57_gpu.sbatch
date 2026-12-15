#!/bin/bash
#SBATCH --job-name=exp57_gpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_rtx
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
# exp_57 GPU stages (STAGE):
#   prep    tests (tests/test_exp57_sensory_noise.py + related suites), per-channel SD file, motor-noise targets
#           (eval with motor noise on of codol-cn{0.2,0.4,0.7}-sl s0-15); exits 1 if the exp57 tests fail
#   eval    training check (codol_pilot_eval + codol_plateau_ckpt) and eval_noisy of the run dirs in $DIRS
#   measure eval + recordings (scripts/codol_measure.py --out results/motornet/exp57/rec) of $CELLS seeds 0-15
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest JAX_PLATFORMS=cuda
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) stage=$STAGE"
S=scripts/exp57_sensory_noise.py
F="grep -v ^WARNING\|^I0000\|^E0000"
CK=checkpoints/motornet/2link_muscle_mn/codol_reach
if [ "$STAGE" = "prep" ]; then
  python -m pytest tests/test_exp57_sensory_noise.py -q -p no:cacheprovider --tb=short 2>&1 | tail -30
  rc=${PIPESTATUS[0]}; echo "exp57 tests rc=$rc $(date)"
  [ $rc -eq 0 ] || exit 1
  python $S obs_sd 2>&1 | $F
  rc=${PIPESTATUS[0]}; echo "obs_sd rc=$rc $(date)"
  [ $rc -eq 0 ] || exit 1
  python $S eval_noisy $(ls -d $CK/2link_muscle_mn__gru64__codol-cn0.[247]-sl__s{0..15}) 2>&1 | $F
  echo "eval_noisy rc=${PIPESTATUS[0]} $(date)"
  python -m pytest tests/test_mn_codol.py tests/test_train_supervised.py -q -p no:cacheprovider --tb=line 2>&1 | tail -15
  echo "related tests rc=${PIPESTATUS[0]} $(date)"
fi
if [ "$STAGE" = "eval" ] || [ "$STAGE" = "measure" ]; then
  if [ "$STAGE" = "measure" ]; then
    DIRS=""
    for c in ${CELLS//,/ }; do DIRS="$DIRS $(ls -d $CK/2link_muscle_mn__gru64__${c}__s{0..15})"; done
  fi
  python scripts/codol_pilot_eval.py $DIRS 2>&1 | $F
  python scripts/codol_plateau_ckpt.py $DIRS 2>&1 | $F
  python $S eval_noisy $DIRS 2>&1 | $F
  echo "eval rc=${PIPESTATUS[0]} $(date)"
fi
if [ "$STAGE" = "measure" ]; then
  python scripts/codol_measure.py --cells $CELLS --seeds 0-15 --out results/motornet/exp57/rec 2>&1 | $F
  echo "measure rc=${PIPESTATUS[0]} $(date)"
fi
