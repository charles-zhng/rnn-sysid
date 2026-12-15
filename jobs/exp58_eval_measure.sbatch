#!/bin/bash
#SBATCH --job-name=exp58_eval_measure
#SBATCH --output=logs/exp58/%x_%j.out
#SBATCH --error=logs/exp58/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
# exp_58 equivalence: training check (256 fixed test reaches + 80 % checkpoint) and recordings of the ppo_vmap
# networks (codol-vmap s100-107), then the CPU comparisons with brax codol (scripts/exp58_equivalence.py).
# Partition/account on the command line. STAGE=all (default) | analyze (CPU part only)
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
F="grep -v ^WARNING\|^I0000\|^E0000"
CK=checkpoints/motornet/2link_muscle_mn/codol_reach
if [ "${STAGE:-all}" = "all" ]; then
  DIRS=$(ls -d $CK/2link_muscle_mn__gru64__codol-vmap__s10[0-7])
  echo "eval $(echo $DIRS | wc -w) runs"
  JAX_PLATFORMS=cuda python scripts/codol_pilot_eval.py $DIRS 2>&1 | $F
  JAX_PLATFORMS=cuda python scripts/codol_plateau_ckpt.py $DIRS 2>&1 | $F
  JAX_PLATFORMS=cuda python scripts/exp58_equivalence.py measure 2>&1 | $F
  echo "measure rc=${PIPESTATUS[0]} $(date)"
fi
for st in curves perf nearest; do
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python scripts/exp58_equivalence.py $st 2>&1 | $F
  echo "$st rc=${PIPESTATUS[0]} $(date)"
done
echo "end=$(date)"
