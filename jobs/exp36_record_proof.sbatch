#!/bin/bash
#SBATCH --job-name=exp36_rec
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
# Recording pipeline on the JAX MotorNet arm for one network: exp5 --stage sim, then exp19 (inertia0.75, inertia2).
# sbatch --export=ALL,REGIME=base,SEED=900 jobs/exp36_record_proof.sbatch
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda MUJOCO_GL=egl
echo "host=$(hostname) start=$(date) regime=$REGIME seed=$SEED"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 2000 > logs/exp36_rec_${SLURM_JOB_ID}_gpumem.txt &
SMI=$!
t0=$(date +%s)
python experiments/exp5_discrimination.py --stage sim --size 64 --regime $REGIME --seed $SEED || exit 1
t1=$(date +%s)
echo "exp5 sim wall ${REGIME} s${SEED}: $((t1 - t0)) s"
python experiments/exp19_bodies.py --size 64 --regime $REGIME --seed $SEED --bodies inertia0.75 inertia2 || exit 1
t2=$(date +%s)
echo "exp19 wall ${REGIME} s${SEED}: $((t2 - t1)) s"
kill $SMI
echo "peak GPU memory (MiB): $(sort -n logs/exp36_rec_${SLURM_JOB_ID}_gpumem.txt | tail -1)"
echo "end=$(date)"
