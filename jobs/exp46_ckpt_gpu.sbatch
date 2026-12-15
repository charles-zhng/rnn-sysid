#!/bin/bash
#SBATCH --job-name=exp46_ckpt_gpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# exp_46: tests, then evaluation + measurements of the 48e9 critic-as-baseline checkpoints (codol_ladder_checkpoints.py --set long)
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
export TMPDIR=${SCRATCH_DIR:-$PWD/scratch}/pytest_tmp
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date)"
python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/ladder_ckpt tests/test_ladder_checkpoints.py
echo "tests rc=$?"
python report/codol_ladder_checkpoints.py --set long --stage gpu 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
echo "rc=${PIPESTATUS[0]} end=$(date)"
