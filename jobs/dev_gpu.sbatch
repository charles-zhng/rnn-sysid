#!/bin/bash
#SBATCH --job-name=sysid_dev
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_rtx
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --exclude=holygpu8a19102
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
# Holder allocation for interactive development: commands run via `srun --jobid --overlap`.
sleep infinity
