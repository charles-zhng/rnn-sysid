#!/bin/bash
#SBATCH --job-name=exp36_bench_sl
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# exp_36: supervised-trainer benchmarks, one process at a time on one GPU. CONFIGS = ';'-separated argument lists
# for scripts/exp36_bench_sl.py (each must include --bench N).
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
echo "host=$(hostname) start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
IFS=';' read -ra CFG <<< "$CONFIGS"
for c in "${CFG[@]}"; do
  echo "=== $c  $(date +%H:%M:%S)"
  timeout 1200 python scripts/exp36_bench_sl.py $c 2>&1 | grep -v "^WARNING\|^I0000\|^E0000" | tail -5
done
echo "end=$(date)"
