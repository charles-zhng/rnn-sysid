#!/bin/bash
#SBATCH --job-name=exp36_rl_arr
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:20:00
# exp_36: RL (recurrent PPO) one network per array task, seed = SLURM_ARRAY_TASK_ID; extra args passed through.
#   sbatch --array=4-15 jobs/exp36_rl_array.sbatch --regime base --total-steps 3000000000 --entropy-final 0
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
echo "host=$(hostname) start=$(date) seed=$SLURM_ARRAY_TASK_ID args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m rnn_sysid.train_variants --seed $SLURM_ARRAY_TASK_ID "$@"
echo "train rc=$? end=$(date)"
