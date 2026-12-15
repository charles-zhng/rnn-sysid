#!/bin/bash
#SBATCH --job-name=exp40_cmp
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=sapphire
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# exp_40 distances and figures (CPU): sbatch jobs/exp40_compare.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
echo "host=$(hostname) start=$(date)"
python report/exp40_compare.py 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "compare rc=${PIPESTATUS[0]}"
python report/exp40_figs.py 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "figs rc=${PIPESTATUS[0]} end=$(date)"
