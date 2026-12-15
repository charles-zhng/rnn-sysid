#!/bin/bash
#SBATCH --job-name=exp36_recpack
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
# exp_36 recordings, several networks in parallel on one GPU. Each line of $TASKFILE is one network's shell
# command (exp5 --stage sim, then exp19 on inertia0.75 and inertia2). Array task i runs lines i*PER+1 .. (i+1)*PER.
# sbatch --array=0-7 --export=ALL,TASKFILE=jobs/tasks_exp36_record_rl.txt,PER=4 jobs/exp36_record_pack.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda MUJOCO_GL=egl
export OMP_NUM_THREADS=$(( SLURM_CPUS_PER_TASK / PER > 0 ? SLURM_CPUS_PER_TASK / PER : 1 ))
FIRST=$(( SLURM_ARRAY_TASK_ID * PER + 1 )); LAST=$(( (SLURM_ARRAY_TASK_ID + 1) * PER ))
echo "host=$(hostname) start=$(date) file=$TASKFILE lines=$FIRST-$LAST omp=$OMP_NUM_THREADS"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 5000 > logs/exp36_recpack_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_gpumem.txt &
SMI=$!
i=0; PIDS=()
while IFS= read -r line; do
  [ -z "$line" ] && continue
  i=$((i + 1))
  ( t0=$(date +%s); bash -c "$line" > logs/exp36_recpack_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${i}.log 2>&1
    echo "rc=$? wall=$(( $(date +%s) - t0 )) s :: $line" ) &
  PIDS+=($!)
done < <(sed -n "${FIRST},${LAST}p" "$TASKFILE")
wait "${PIDS[@]}"
kill $SMI
echo "peak GPU memory (MiB): $(sort -n logs/exp36_recpack_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_gpumem.txt | tail -1)"
echo "end=$(date)"
