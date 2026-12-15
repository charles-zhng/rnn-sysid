#!/bin/bash
#SBATCH --job-name=exp36_sl_sweep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
# exp_36: several supervised runs in parallel on one GPU. CONFIGS = ';'-separated train_supervised argument lists;
# each run logs to logs/exp36_sl_<job>_<i>.log.
#   sbatch --export=ALL,CONFIGS="--regime base --tag _a;--regime base --lr 3e-3 --tag _b" jobs/exp36_sl_sweep.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
echo "host=$(hostname) start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
( while true; do echo "gpu_mem $(date +%H:%M:%S) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"; sleep 120; done ) &
IFS=';' read -ra CFG <<< "$CONFIGS"
for i in "${!CFG[@]}"; do
  echo "run $i: ${CFG[$i]} -> logs/exp36_sl_${SLURM_JOB_ID}_$i.log"
  python -m rnn_sysid.train_supervised ${CFG[$i]} > logs/exp36_sl_${SLURM_JOB_ID}_$i.log 2>&1 &
done
wait -n; while [ $(jobs -rp | wc -l) -gt 1 ]; do wait -n; done
echo "all done end=$(date)"
kill %1
