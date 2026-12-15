#!/bin/bash
#SBATCH --job-name=exp56_eval_measure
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
# exp_56: training check (256 fixed test reaches + 80 % checkpoint) of the new networks, then their recordings on their
# own arm (one process per cell, in parallel on one GPU), then the CPU analysis + figure (same node).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
S=scripts/exp56_fig2_retrained.py
F="grep -v ^WARNING\|^I0000\|^E0000"
CK=checkpoints/motornet/2link_muscle_mn/codol_reach
STAGE=${STAGE:-all}
if [ "$STAGE" = "all" ]; then
  DIRS="$(ls -d $CK/2link_muscle_mn__gru64__{codol-ent4x,codol-u60k-sl}__s1{0[89],1[0-5]}) $(ls -d $CK/2link_muscle_mn__gru64__codol-m{1.5,2}-{ent4x,u60k-sl}__s10[0-7])"
  echo "eval $(echo $DIRS | wc -w) runs"
  JAX_PLATFORMS=cuda python scripts/codol_pilot_eval.py $DIRS 2>&1 | $F
  JAX_PLATFORMS=cuda python scripts/codol_plateau_ckpt.py $DIRS 2>&1 | $F
fi
if [ "$STAGE" != "analyze" ]; then
  pids=()
  i=0
  for spec in "codol-ent4x 108-115 1" "codol-u60k-sl 108-115 1" "codol-m1.5-ent4x 100-107 1.5" \
              "codol-m1.5-u60k-sl 100-107 1.5" "codol-m2-ent4x 100-107 2" "codol-m2-u60k-sl 100-107 2"; do
    set -- $spec
    JAX_PLATFORMS=cuda python $S measure --cell $1 --seeds $2 --scale $3 > logs/exp56_measure_${i}_${SLURM_JOB_ID}.log 2>&1 &
    pids+=($!)
    i=$((i + 1))
  done
  rc=0
  for p in "${pids[@]}"; do wait $p || rc=1; done
  for i in 0 1 2 3 4 5; do echo "== measure $i"; $F logs/exp56_measure_${i}_${SLURM_JOB_ID}.log | tail -10; done
  echo "measure rc=$rc $(date)"
  [ $rc -eq 0 ] || exit 1
fi
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python $S analyze 2>&1 | $F
echo "analyze rc=${PIPESTATUS[0]} $(date)"
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python report/paper_figs/fig2_retrained.py 2>&1 | $F
echo "fig rc=${PIPESTATUS[0]} end=$(date)"
