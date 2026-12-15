#!/bin/bash
#SBATCH --job-name=exp36_pilot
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
# exp_36 stage 0: supervised (BPTT) training of one network on the JAX MotorNet arm.
# Arguments after the script name go to train_supervised, e.g.
#   sbatch jobs/exp36_pilot.sbatch --regime base --seed 0 --updates 400 --batch 64 --eval-every 20 --tag _pilot
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
echo "host=$(hostname) start=$(date) args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv
( while true; do echo "gpu_mem $(date +%H:%M:%S) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; sleep 60; done ) &
python -m rnn_sysid.train_supervised "$@"
echo "train rc=$? end=$(date)"
kill %1
