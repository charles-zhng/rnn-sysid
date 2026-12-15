#!/bin/bash
#SBATCH --job-name=exp54_ckpt_gpu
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
# exp_54 / Fig 6: evaluation + codol_measure recordings of the pilot networks at checkpoints every ~6e9 env steps
# (report/exp54_ckpt.py --stage gpu). Partition overridden on the command line (-p).
#   sbatch -p <partition> --export=ALL,CELLS=<cell:cell> (":" separates; sbatch --export splits on commas) jobs/exp54_ckpt_gpu.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start=$(date) cells=$CELLS"
python report/exp54_ckpt.py --stage gpu --cells ${CELLS:-codol-fs0.2-pglin-eq48e9,codol-fs0.2-pgcritic-eq48e9,codol-fs0.2-a2c-eq48e9,codol-fs0.2-noclip-eq48e9,codol-fs0.2-eq48e9} 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
rc=${PIPESTATUS[0]}; echo "rc=$rc end=$(date)"
exit $rc
