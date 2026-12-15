#!/bin/bash
#SBATCH --job-name=exp55e_measure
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
# exp_55 round 5 (SL 10 ms at 60k updates + 30 ms): STAGE=eval -> training check (256 test reaches + 80 % checkpoint) of the supervised 10 ms 60k runs;
# STAGE=all -> eval, round tests, recordings of the supervised 10 ms networks (RL 10 ms reused from round 4) (d1; 30 ms and no-delay recordings reused from
# round 2), analysis of r5_fig2nd and r5_newnd (CPU). STAGE=measure skips the eval; STAGE=analyze only analyzes.
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
S=scripts/exp55_delay.py
F="grep -v ^WARNING\|^I0000\|^E0000"
CK=checkpoints/motornet/2link_muscle_mn/codol_reach
STAGE=${STAGE:-all}
if [ "$STAGE" = "all" ] || [ "$STAGE" = "eval" ]; then
  DIRS=$(ls -d $CK/2link_muscle_mn__gru64__codol-d1-u60k-sl__s10[0-7])
  JAX_PLATFORMS=cuda python scripts/codol_pilot_eval.py $DIRS 2>&1 | $F
  JAX_PLATFORMS=cuda python scripts/codol_plateau_ckpt.py $DIRS 2>&1 | $F
  JAX_PLATFORMS=cpu python $S check --round r5_fig2nd 2>&1 | $F
  JAX_PLATFORMS=cpu python $S check --round r5_newnd 2>&1 | $F
  [ "$STAGE" = "eval" ] && exit 0
fi
if [ "$STAGE" != "analyze" ]; then
  JAX_PLATFORMS=cpu python -m pytest tests/test_exp55_delay.py -q -p no:cacheprovider -k "round or aligned" 2>&1 | tail -5
  JAX_PLATFORMS=cuda python $S measure --round r5_fig2nd --delay 1 --learners sl 2>&1 | $F
  rc=${PIPESTATUS[0]}; echo "measure rc=$rc $(date)"
  [ $rc -eq 0 ] || exit 1
fi
for r in r5_fig2nd r5_newnd; do
  echo "######## analyze $r"
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python $S analyze --round $r 2>&1 | $F
  echo "analyze $r rc=${PIPESTATUS[0]} $(date)"
done
