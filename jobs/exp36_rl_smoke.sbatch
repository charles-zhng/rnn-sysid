#!/bin/bash
#SBATCH --job-name=exp36_rl_smoke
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
# exp_36: RL (recurrent PPO via MTA's trainer) smoke test on the JAX MotorNet arm.
#   sbatch jobs/exp36_rl_smoke.sbatch --regime base --hidden 64 --seed 0 --total-steps 30000000 --tag _smoke
# After training, loads params_final.pkl through mn_env.load_checkpoint and runs 64 test reaches.
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
echo "host=$(hostname) start=$(date) args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv
( while true; do echo "gpu_mem $(date +%H:%M:%S) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; sleep 60; done ) &
python -m rnn_sysid.train_variants "$@"
echo "train rc=$? end=$(date)"
RUN_DIR=$(grep -o "^run_dir: .*" logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out | head -1 | cut -d" " -f2)
python scripts/exp36_load_eval.py "$RUN_DIR"
kill %1
