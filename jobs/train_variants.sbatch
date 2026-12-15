#!/bin/bash
#SBATCH --job-name=sysid_train
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_rtx
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-14
# 15 controllers: GRU-64 {base,lowfb,highfb} x s{0,1,2}; GRU-256 {lowfb,highfb} x s{20,21,22}.
# v3 GRU-256 took ~70 min for 1.5B steps on one GPU.
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
RUNS=(
  "64 base 0" "64 base 1" "64 base 2"
  "64 lowfb 0" "64 lowfb 1" "64 lowfb 2"
  "64 highfb 0" "64 highfb 1" "64 highfb 2"
  "256 lowfb 20" "256 lowfb 21" "256 lowfb 22"
  "256 highfb 20" "256 highfb 21" "256 highfb 22"
)
read H R S <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
echo "host=$(hostname) task=$SLURM_ARRAY_TASK_ID hidden=$H regime=$R seed=$S steps=${TOTAL_STEPS:-1500000000}"
python -m rnn_sysid.train_variants --hidden $H --regime $R --seed $S --total-steps ${TOTAL_STEPS:-1500000000} ${TAG:+--tag $TAG}
