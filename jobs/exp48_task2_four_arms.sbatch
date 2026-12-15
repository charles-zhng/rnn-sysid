#!/bin/bash
#SBATCH --job-name=exp48_four_arms
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
# exp_48: task 2 networks (codol, codol-sl, seeds 0-15) on the four arms of exp_36 (mass and inertia x0.75/1/1.5/2).
# The four arms are recorded as four parallel processes on one GPU, then signatures and scores on CPU (same node).
#   sbatch jobs/exp48_task2_four_arms.sbatch          (STAGE=analyze skips the recordings)
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
S=scripts/exp48_task2_four_arms.py
F="grep -v ^WARNING\|^I0000\|^E0000"
if [ "${STAGE:-all}" != "analyze" ]; then
  pids=()
  for sc in 0.75 1.0 1.5 2.0; do
    JAX_PLATFORMS=cuda python $S measure --scale $sc > logs/exp48_measure_${sc}_${SLURM_JOB_ID}.log 2>&1 &
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]}"; do wait $p || rc=1; done
  for sc in 0.75 1.0 1.5 2.0; do echo "== scale $sc"; $F logs/exp48_measure_${sc}_${SLURM_JOB_ID}.log | tail -40; done
  echo "measure rc=$rc $(date)"
  [ $rc -eq 0 ] || exit 1
fi
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python $S analyze 2>&1 | $F
echo "rc=${PIPESTATUS[0]} end=$(date)"
