#!/bin/bash
#SBATCH --job-name=packed_tasks
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_requeue
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=06:00:00
# Runs lines FIRST..LAST (1-based) of $TASKFILE as parallel python processes on one GPU, PAR at a time.
# sbatch --export=ALL,TASKFILE=jobs/tasks_x.txt,FIRST=1,LAST=32,PAR=8 jobs/packed_tasks.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
echo "host=$(hostname) start=$(date) file=$TASKFILE lines=$FIRST-$LAST par=$PAR"
nvidia-smi --query-gpu=name,memory.total --format=csv
sed -n "${FIRST},${LAST}p" "$TASKFILE" | xargs -P "$PAR" -I{} sh -c 'python {} > "logs/packed_${SLURM_JOB_ID}_$(echo {} | tr " /" "__").log" 2>&1; echo "done rc=$? {}"'
echo "end=$(date)"
