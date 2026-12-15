#!/bin/bash
#SBATCH --job-name=exp54_updates_gpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
# exp_54 / fig6_updates: evaluation + codol_measure recordings of rungs 4-5 at extra early checkpoints
# (report/exp54_updates.py --stage gpu; no training). Partition may be overridden with -p.
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
export TMPDIR=${SCRATCH_DIR:-$PWD/scratch}/tmp; mkdir -p $TMPDIR
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
python report/exp54_updates.py --stage gpu 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
rc=${PIPESTATUS[0]}; echo "rc=$rc end=$(date)"
exit $rc
