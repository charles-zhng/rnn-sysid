#!/bin/bash
#SBATCH --job-name=exp58_vbench
#SBATCH --output=logs/exp58/%x_%j.out
#SBATCH --error=logs/exp58/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
# exp_58: ppo_vmap throughput, codol recipe, S seeds per GPU. Partition/account on the command line.
#   sbatch -p gpu -A YOUR_ACCOUNT --export=ALL,SEEDS="1 2 4 8 16",VARIANTS="none" jobs/exp58_vmap_bench.sbatch
# Each (S, variant): 3 epochs of STEPS_PER_EPOCH training steps (524,288 env steps per seed each); throughput =
# median of epochs 2-3. Throwaway runs under scratch. VARIANTS: none | cb (XLA command buffers incl. while loops) | unroll2 (while loops unrolled x2) | cbunroll |
# nocb | any literal XLA_FLAGS string
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl JAX_PLATFORMS=cuda
SPE=${STEPS_PER_EPOCH:-20}
OUTR=${SCRATCH_DIR:-$PWD/scratch}/exp58_bench/${SLURM_JOB_ID}
mkdir -p $OUTR logs/exp58
echo "host=$(hostname) start=$(date) SEEDS=$SEEDS VARIANTS=$VARIANTS SPE=$SPE"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi dmon -s puc -o T -d 5 > logs/exp58/${SLURM_JOB_ID}_vbench_dmon.txt 2>&1 &
for V in ${VARIANTS:-none}; do
  case $V in
    none) XF="" ;;
    cb) XF="--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,WHILE,CONDITIONAL --xla_gpu_graph_min_graph_size=1" ;;
    cbunroll) XF="--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,WHILE,CONDITIONAL --xla_gpu_graph_min_graph_size=1 --xla_gpu_enable_while_loop_unrolling=WHILE_LOOP_UNROLLING_DOUBLE_BUFFER" ;;
    unroll2) XF="--xla_gpu_enable_while_loop_unrolling=WHILE_LOOP_UNROLLING_DOUBLE_BUFFER" ;;
    nocb) XF="--xla_gpu_enable_command_buffer=" ;;
    *) XF="$V" ;;
  esac
  for S in $SEEDS; do
    TOT=$((3 * SPE * 524288))
    echo "=== variant=$V S=$S $(date +%H:%M:%S)"
    XLA_FLAGS="$XF" python -m rnn_sysid.ppo_vmap --seeds 100-$((99 + S)) --total-steps $TOT --entropy-final 0 \
      --codol-init project --ppo entropy_final=0.001 num_evals=4 --no-checkpoints --tag _bench_${V}_S${S} \
      --output-root $OUTR 2>&1 | grep --line-buffered -E "epoch|host:|init|Error|error|Traceback|OOM|RESOURCE" | head -40
    nvidia-smi --query-gpu=memory.used --format=csv,noheader
  done
done
echo "end=$(date)"
