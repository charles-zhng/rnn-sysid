#!/bin/bash
#SBATCH --job-name=dsatune_pm
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_rtx
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-11
# InputDSA re-tuning, point mass Exp 3: one (tau, G) cell per task.
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
python experiments/inputdsa_tuning_pointmass.py --cell $SLURM_ARRAY_TASK_ID --reps ${REPS:-10}
