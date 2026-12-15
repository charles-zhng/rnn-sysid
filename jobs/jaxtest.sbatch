#!/bin/bash
#SBATCH --job-name=jaxtest
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_rtx
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --exclude=holygpu8a19102,holygpu8a19206
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
cd $SLURM_SUBMIT_DIR && source .venv/bin/activate
hostname; time timeout 600 python -c 'import jax; print(jax.devices())'
