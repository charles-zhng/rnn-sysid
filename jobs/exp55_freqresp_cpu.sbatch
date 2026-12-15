#!/bin/bash
#SBATCH --job-name=exp55_freqresp
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
# exp_55 r5_newnd: frequency-response comparison of the feedback filter (scripts/exp55_freqresp.py).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
export TMPDIR=${SCRATCH_DIR:-$PWD/scratch}/tmp; mkdir -p $TMPDIR
echo "host=$(hostname) start=$(date)"
python scripts/exp55_freqresp.py 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
rc=${PIPESTATUS[0]}; echo "rc=$rc end=$(date)"
exit $rc
