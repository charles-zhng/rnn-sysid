#!/bin/bash
#SBATCH --job-name=codol_smoke
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
# Smoke runs of the Codol task (mn_codol), then load each checkpoint back and roll it out.
#   sbatch jobs/codol_smoke.sbatch sl    supervised: codol-sl and codol-noise-sl, seeds 0-1, 300 updates each,
#                                        then a 16-network speed benchmark
#   sbatch jobs/codol_smoke.sbatch rl    recurrent PPO, seed 0, 3e7 env steps
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
echo "host=$(hostname) start=$(date) mode=$1"
nvidia-smi --query-gpu=name,memory.total --format=csv
SL="--task codol --regime base --seeds 0-1 --updates 300 --eval-every 50 --ckpt-every 300 --batch 256 --lr 1e-3 --trial-clip 10 --tag _smoke"
if [ "$1" = sl ]; then
  for NOISE in paper rl; do
    LOG=logs/codol_smoke_${SLURM_JOB_ID}_sl_$NOISE.log
    python -m rnn_sysid.train_supervised $SL --codol-noise $NOISE > $LOG 2>&1
    echo "train $NOISE rc=$? $(date +%H:%M:%S)"
    grep -v "^WARNING\|^I0000\|^E0000" $LOG | grep "update=\|done in\|run_dirs\|Error\|error" | cut -c1-400
    DIRS=$(grep -o "^run_dirs=.*" $LOG | head -1 | sed "s/^run_dirs=//; s/[][',]/ /g")
    python scripts/codol_load_eval.py $DIRS 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
    echo "load rc=${PIPESTATUS[0]}"
  done
  python -m rnn_sysid.train_supervised --task codol --regime base --seeds 0-15 --batch 256 --lr 1e-3 --trial-clip 10 \
    --eval-every 20 --updates 15000 --bench 3 2>&1 | grep "BENCH\|Error"
  echo "bench rc=${PIPESTATUS[0]} $(date +%H:%M:%S)"
else
  LOG=logs/codol_smoke_${SLURM_JOB_ID}_rl.log
  python -m rnn_sysid.train_variants --task codol --regime base --seed 0 --total-steps 30000000 --tag _smoke > $LOG 2>&1
  echo "train rc=$? $(date +%H:%M:%S)"
  grep "step \|schedule\|observation_size\|Training complete\|Error" $LOG | cut -c1-300
  RUN_DIR=$(grep -o "^run_dir: .*" $LOG | head -1 | cut -d" " -f2)
  python scripts/codol_load_eval.py "$RUN_DIR" 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
  echo "load rc=${PIPESTATUS[0]}"
fi
echo "end=$(date)"
