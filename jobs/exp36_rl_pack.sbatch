#!/bin/bash
#SBATCH --job-name=exp36_rl_pack
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=01:30:00
# exp_36: RL throughput with K processes sharing one GPU (K in $KS), STEPS env steps each; base regime,
# throwaway runs tagged _packK<k>_<i> (seeds 100+i), logs logs/exp36_rl_pack_<job>_K<k>_<i>.log.
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
echo "host=$(hostname) start=$(date) KS=$KS STEPS=$STEPS"
nvidia-smi --query-gpu=name,memory.total --format=csv
for K in $KS; do
  echo "=== K=$K start $(date +%H:%M:%S)"
  t0=$(date +%s)
  for i in $(seq 0 $((K-1))); do
    python -m rnn_sysid.train_variants --regime base --seed $((100+i)) --total-steps $STEPS --tag _packK${K}_$i \
      > logs/exp36_rl_pack_${SLURM_JOB_ID}_K${K}_$i.log 2>&1 &
  done
  sleep 90; echo "gpu during K=$K: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  wait
  echo "=== K=$K wall $(( $(date +%s) - t0 )) s"
done
echo "end=$(date)"
