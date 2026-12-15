#!/bin/bash
#SBATCH --job-name=exp58_bench
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
# exp_58: RL throughput benchmarks for the task 2 (codol) recipe on one H100. Throwaway runs tagged _prof*.
#   sbatch --export=ALL,PHASES="base base_rep ep1 ep2 xla_cb env16k" jobs/exp58_bench.sbatch
#   sbatch --export=ALL,PHASES="pack2 pack4 mps2 mps4" jobs/exp58_bench.sbatch
# Per-run logs: logs/exp58/<job>_<phase>_<i>.log; GPU monitor: logs/exp58/<job>_dmon.txt (+ _dcgm.txt if dcgmi exists).
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
STEPS=${STEPS:-200000000}
OUT=logs/exp58; mkdir -p $OUT
P=$OUT/${SLURM_JOB_ID}
echo "host=$(hostname) start=$(date) PHASES=$PHASES STEPS=$STEPS"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_mode --format=csv
echo "mps binary: $(command -v nvidia-cuda-mps-control || echo none); dcgmi: $(command -v dcgmi || echo none)"
nvidia-smi dmon -s puc -o T -d 1 > ${P}_dmon.txt 2>&1 &
DMON=$!
if command -v dcgmi > /dev/null; then
  # 1002 SM active, 1003 SM occupancy, 1005 DRAM active
  dcgmi dmon -e 1002,1003,1005 -d 1000 > ${P}_dcgm.txt 2>&1 &
  DCGM=$!
fi

RECIPE="--task codol --regime base --entropy-final 0 --codol-init project"
run() {  # run <phase> <i> <seed> [extra --ppo items...]; XF env var = extra XLA flags
  local ph=$1 i=$2 seed=$3; shift 3
  XLA_FLAGS="${XF:-}" python -m rnn_sysid.train_variants $RECIPE --total-steps $STEPS --seed $seed \
    --ppo entropy_final=0.001 "$@" --tag _prof_${ph}_$i > ${P}_${ph}_$i.log 2>&1
  echo "  $ph/$i rc=$?"
}
pack() {  # pack <phase> <K>
  local ph=$1 K=$2 t0=$(date +%s)
  for i in $(seq 0 $((K-1))); do run $ph $i $((100+i)) & done
  sleep 120; echo "  gpu during $ph: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  wait $(jobs -p | grep -v -w -e $DMON -e ${DCGM:-0})
  echo "  $ph wall $(( $(date +%s) - t0 )) s"
}
mps_start() {
  export CUDA_MPS_PIPE_DIRECTORY=${SCRATCH_DIR:-$PWD/scratch}/mps/${SLURM_JOB_ID}/pipe
  export CUDA_MPS_LOG_DIRECTORY=${SCRATCH_DIR:-$PWD/scratch}/mps/${SLURM_JOB_ID}/log
  mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
  nvidia-cuda-mps-control -d && echo "  MPS daemon started"
}
mps_stop() { echo quit | nvidia-cuda-mps-control; sleep 3; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; }

for PH in $PHASES; do
  echo "=== $PH start $(date +%H:%M:%S)"
  case $PH in
    base|base_rep) run $PH 0 100 ;;
    ep1) run $PH 0 100 update_epochs=1 ;;
    ep2) run $PH 0 100 update_epochs=2 ;;
    env16k) run $PH 0 100 num_envs=16384 batch_size=1024 ;;
    xla_cb) XF="--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,WHILE,CONDITIONAL" run $PH 0 100 ;;
    xla_nocb) XF="--xla_gpu_enable_command_buffer=" run $PH 0 100 ;;
    pack2) pack $PH 2 ;;
    pack4) pack $PH 4 ;;
    mps2) mps_start; pack $PH 2; mps_stop ;;
    mps4) mps_start; pack $PH 4; mps_stop ;;
    *) echo "unknown phase $PH" ;;
  esac
  echo "=== $PH end $(date +%H:%M:%S)"
done
kill $DMON ${DCGM:-} 2> /dev/null
echo "end=$(date)"
