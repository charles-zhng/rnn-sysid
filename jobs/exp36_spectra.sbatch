#!/bin/bash
#SBATCH --job-name=exp36_spectra
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# Jacobian spectra, fixed points and Lyapunov exponents (scripts/exp36_spectra.py). Each line of $ARGS_LIST (separated
# by ';') is one `run` call, executed in sequence:
#   export ARGS_LIST="run --task center_out --cells base,base-sl --seeds 0;run --task codol --cells codol --seeds 0"
#   sbatch --export=ALL jobs/exp36_spectra.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) ARGS_LIST=$ARGS_LIST"
rc_all=0
IFS=';' read -ra CALLS <<< "$ARGS_LIST"
for c in "${CALLS[@]}"; do
  echo "=== $c ($(date +%H:%M:%S))"
  python scripts/exp36_spectra.py $c 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
  rc=${PIPESTATUS[0]}; echo "rc=$rc call=$c"
  [ $rc -ne 0 ] && rc_all=$rc
done
echo "rc_all=$rc_all end=$(date)"
