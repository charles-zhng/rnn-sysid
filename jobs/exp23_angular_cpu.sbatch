#!/bin/bash
#SBATCH --job-name=exp23_angular
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=sapphire
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
cd $SLURM_SUBMIT_DIR
source .venv/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 JAX_PLATFORMS=cpu
for o in "default|nominal" "default|altered" "tuned|nominal" "tuned|altered"; do
  python experiments/exp23_dsa_tuning.py --part compare --lib feedback --angular --device cpu --only "$o" > "logs/exp23_angular_${SLURM_JOB_ID}_${o/|/_}.log" 2>&1 &
done
wait
