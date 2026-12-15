#!/bin/bash
#SBATCH --job-name=exp53_eval_measure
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
# exp_53: training check (256 fixed test reaches + 80 % checkpoint) of the 32 new networks on their own arm, then the
# recordings on their own arm (both arms in parallel on one GPU), then signatures, distances and scores (CPU, same node).
#   sbatch jobs/exp53_eval_measure.sbatch      (STAGE=measure skips the eval; STAGE=analyze runs only the analysis)
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
S=scripts/exp53_heavier_arm.py
F="grep -v ^WARNING\|^I0000\|^E0000"
CK=checkpoints/motornet/2link_muscle_mn/codol_reach
STAGE=${STAGE:-all}
if [ "$STAGE" = "all" ]; then
  DIRS=$(ls -d $CK/2link_muscle_mn__gru64__codol-m{1.5,2}{,-sl}__s10[0-7])
  JAX_PLATFORMS=cuda python scripts/codol_pilot_eval.py $DIRS 2>&1 | $F
  JAX_PLATFORMS=cuda python scripts/codol_plateau_ckpt.py $DIRS 2>&1 | $F
  JAX_PLATFORMS=cpu python $S check 2>&1 | $F
fi
if [ "$STAGE" != "analyze" ]; then
  pids=()
  for sc in 1.5 2.0; do
    JAX_PLATFORMS=cuda python $S measure --scale $sc > logs/exp53_measure_${sc}_${SLURM_JOB_ID}.log 2>&1 &
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]}"; do wait $p || rc=1; done
  for sc in 1.5 2.0; do echo "== scale $sc"; $F logs/exp53_measure_${sc}_${SLURM_JOB_ID}.log | tail -25; done
  echo "measure rc=$rc $(date)"
  [ $rc -eq 0 ] || exit 1
fi
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python $S analyze 2>&1 | $F
echo "rc=${PIPESTATUS[0]} end=$(date)"
