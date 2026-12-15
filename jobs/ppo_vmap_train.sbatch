#!/bin/bash
#SBATCH --job-name=ppo_vmap
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
# Seed-batched RL training (rnn_sysid.ppo_vmap, exp_58): one GPU trains all seeds of one task line together.
# Task file: one line per array task, the arguments of `python -m rnn_sysid.ppo_vmap` (the train_variants --task codol
# flags, with --seeds instead of --seed); no comment or blank lines (line i+1 is array task i). Example lines
# (Figure 2 RL recipe, 8 seeds; exp55/56 x4 entropy schedule with a 1-step sensory delay):
#   --seeds 100-107 --total-steps 6000000000 --entropy-final 0 --ppo entropy_final=0.001 --codol-init project
#   --seeds 100-107 --total-steps 6000000000 --entropy-final 0 --codol-init project --regime-suffix=-ent4x --ppo ent_coef=0.02 entropy_final=0.004 --delay 1
# Submit (one partition per job; override on the command line, e.g. -p gpu -A YOUR_ACCOUNT):
#   sbatch --array=0-$(($(wc -l < jobs/tasks_x.txt) - 1)) --export=ALL,TASKFILE=jobs/tasks_x.txt jobs/ppo_vmap_train.sbatch
# Walltime: 8 seeds x 6e9 steps; see exp_58 for measured throughput per GPU type and size --time from it.
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
# preallocated pool (on-demand growth fragments and fails for >= 24 seeds on 40 GB); ~0.5 GiB per seed
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 MUJOCO_GL=egl JAX_PLATFORMS=cuda
export XLA_FLAGS="${XLA_FLAGS:-}"
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) task=$SLURM_ARRAY_TASK_ID"
echo "args: $ARGS"
python -m rnn_sysid.ppo_vmap $ARGS 2>&1 | grep --line-buffered -v "^WARNING\|^I0000\|^E0000"
rc=${PIPESTATUS[0]}
echo "rc=$rc end=$(date)"
exit $rc
