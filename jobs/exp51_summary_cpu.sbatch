#!/bin/bash
#SBATCH --job-name=exp51_summary_cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# exp_51, CPU stage after jobs/exp51_measure.sbatch: tests, signatures + positions + summary
# (report/exp50_51_summary.py --exp 51 -> results/motornet/exp51/summary.json), then the set table.
#   sbatch --dependency=afterok:<exp51_measure job> jobs/exp51_summary_cpu.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
export TMPDIR=${SCRATCH_DIR:-$PWD/scratch}/pytest_tmp
mkdir -p $TMPDIR
F="grep -v ^WARNING\|^I0000\|^E0000"
FAIL=0
echo "host=$(hostname) start=$(date)"
python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/exp51_summary tests/test_exp50_51_summary.py
rc=$?; echo "tests rc=$rc"; [ $rc = 0 ] || FAIL=1
python report/exp50_51_summary.py --exp 51 2>&1 | $F
rc=${PIPESTATUS[0]}; echo "summary rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
python3 scripts/codol_set_table.py --cells codol-fs0.2-noclip-alr45-24e9,codol-fs0.2-noclip-alr80-24e9,codol-fs0.2-noclip-lr45-24e9,codol-fs0.2-noclip-lr60-24e9,codol-fs0.2-clip0.3,codol-fs0.2-clip0.1-12e9,codol-fs0.2
echo "FAIL=$FAIL end=$(date)"
exit $FAIL
