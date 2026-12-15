#!/bin/bash
#SBATCH --job-name=exp58_dev
#SBATCH --output=logs/exp58/%x_%j.out
#SBATCH --error=logs/exp58/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
# exp_58 ppo_vmap development: holder allocation; commands run with `srun --jobid=<id> --overlap ...`.
# Partition/account on the command line: sbatch -p gpu_test -A YOUR_ACCOUNT jobs/exp58_dev_holder.sbatch
nvidia-smi --query-gpu=name,memory.total --format=csv
sleep infinity
