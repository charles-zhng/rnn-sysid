#!/bin/bash
#SBATCH --job-name=exp36_switch_post
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
# exp_36, 2026-11-25: task 1 collect steps and figures after the RL varied-body set became varbody-u300
# (after the spectra run, the kinematics rollouts and the analyze_exp36 presets). CPU only.
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu MPLBACKEND=Agg
echo "host=$(hostname) start=$(date)"
for c in "scripts/exp36_kinematics.py analyze" "scripts/exp36_features.py collect" "report/exp36_features_fig.py" \
         "scripts/exp36_spectra.py collect" "report/exp36_spectra_fig.py" "report/exp36_summary_fig.py" \
         "report/exp36_u300_fig.py"; do
  echo "=== $c ($(date +%H:%M:%S))"
  python $c 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
  echo "rc=${PIPESTATUS[0]} call=$c"
done
echo "end=$(date)"
