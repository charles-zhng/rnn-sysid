#!/bin/bash
#SBATCH --job-name=exp55b_measure
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
# exp_55 round 2: eval of the last RL runs, round tests, recordings (d0, d3, d6 in parallel on one GPU) of the round
# r2_newnd networks (the delayed ones are shared with r2_fig2nd), then analysis of both rounds (CPU).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
S=scripts/exp55_delay.py
F="grep -v ^WARNING\|^I0000\|^E0000"
CK=checkpoints/motornet/2link_muscle_mn/codol_reach
STAGE=${STAGE:-all}
if [ "$STAGE" = "all" ]; then
  DIRS=$(ls -d $CK/2link_muscle_mn__gru64__codol-d6-ent4x__s10[457] $CK/2link_muscle_mn__gru64__codol-d3-ent4x__s107)
  JAX_PLATFORMS=cuda python scripts/codol_pilot_eval.py $DIRS 2>&1 | $F
  JAX_PLATFORMS=cuda python scripts/codol_plateau_ckpt.py $DIRS 2>&1 | $F
  JAX_PLATFORMS=cpu python -m pytest tests/test_exp55_delay.py -q -p no:cacheprovider -k round 2>&1 | tail -5
fi
if [ "$STAGE" != "analyze" ]; then
  pids=()
  for sc in 0 3 6; do
    JAX_PLATFORMS=cuda python $S measure --round r2_newnd --delay $sc > logs/exp55b_measure_${sc}_${SLURM_JOB_ID}.log 2>&1 &
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]}"; do wait $p || rc=1; done
  for sc in 0 3 6; do echo "== delay $sc"; $F logs/exp55b_measure_${sc}_${SLURM_JOB_ID}.log | tail -20; done
  echo "measure rc=$rc $(date)"
  [ $rc -eq 0 ] || exit 1
fi
for r in r2_fig2nd r2_newnd; do
  echo "######## analyze $r"
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python $S analyze --round $r 2>&1 | $F
  echo "analyze $r rc=${PIPESTATUS[0]} $(date)"
done
