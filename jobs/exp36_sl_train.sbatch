#!/bin/bash
#SBATCH --job-name=exp36_sl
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
# exp_36: supervised training of several networks in one process (vmapped over --seeds), then the common test
# on each trained network. CONFIGS = ';'-separated train_supervised argument lists, run one after another.
#   sbatch --export=ALL,CONFIGS="--regime base --seeds 0-3 --st-width 0.005" jobs/exp36_sl_train.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
echo "host=$(hostname) start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
IFS=';' read -ra CFG <<< "$CONFIGS"
for i in "${!CFG[@]}"; do
  LOG=logs/exp36_sl_${SLURM_JOB_ID}_$i.log
  echo "=== run $i: ${CFG[$i]} -> $LOG  $(date +%H:%M:%S)"
  python -m rnn_sysid.train_supervised ${CFG[$i]} > $LOG 2>&1
  echo "train rc=$? $(date +%H:%M:%S)"
  DIRS=$(grep -o "^run_dirs=.*" $LOG | head -1 | sed "s/^run_dirs=//; s/[][',]/ /g")
  python scripts/exp36_common_test.py $DIRS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
done
echo "end=$(date)"
