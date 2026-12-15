#!/bin/bash
#SBATCH --job-name=exp52_summary_cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# exp_52 CPU stage after jobs/exp52_measure.sbatch: summary tests, then report/exp52_summary.py ->
# results/motornet/exp52/summary.json.
#   sbatch --dependency=afterok:<measure job> --export=ALL,RL=<cell>,SL=<cell>,PILOT="c:0-1;c:0-1" jobs/exp52_summary_cpu.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
export TMPDIR=${SCRATCH_DIR:-$PWD/scratch}/pytest_tmp
mkdir -p $TMPDIR
F="grep -v ^WARNING\|^I0000\|^E0000"
FAIL=0
echo "host=$(hostname) start=$(date) rl=$RL sl=$SL pilot=$PILOT"
python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/exp52_summary tests/test_exp52_summary.py
rc=$?; echo "tests rc=$rc"; [ $rc = 0 ] || FAIL=1
python report/exp52_summary.py --rl "$RL" --sl "$SL" --seeds 0-3 --pilot "$PILOT" 2>&1 | $F
rc=${PIPESTATUS[0]}; echo "summary rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
echo "FAIL=$FAIL end=$(date)"
exit $FAIL
