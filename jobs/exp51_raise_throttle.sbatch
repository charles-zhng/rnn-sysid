#!/bin/bash
#SBATCH --job-name=exp51_throttle
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
# exp_51: after exp_50's training array ends, let exp_51's array use all 12 GPU slots.
#   sbatch --dependency=afterany:<exp50 array> --export=ALL,TARGET=<exp51 array> jobs/exp51_raise_throttle.sbatch
scontrol update JobId=$TARGET ArrayTaskThrottle=12 && echo "raised $TARGET to 12 at $(date)"
