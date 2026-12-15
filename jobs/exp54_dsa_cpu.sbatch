#!/bin/bash
#SBATCH --job-name=exp54_dsa_cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# exp_54, CPU stage after all jobs/exp54_eval.sbatch jobs: preliminary positions (2 seeds) and the reward summary
# (report/exp54_dsa.py -> results/motornet/exp54/summary.json).
#   sbatch --dependency=afterok:<eval jobs> jobs/exp54_dsa_cpu.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
echo "host=$(hostname) start=$(date)"
python report/exp54_dsa.py 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
rc=${PIPESTATUS[0]}; echo "dsa rc=$rc end=$(date)"
exit $rc
