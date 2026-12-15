#!/bin/bash
#SBATCH --job-name=exp50_summary_cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# exp_50, CPU stage after jobs/exp50_measure.sbatch: tests, positions along training
# (report/codol_ladder_checkpoints.py --set exp50 --stage cpu -> results/motornet/exp50/positions_along_training.json),
# signatures + positions + summary
# (report/exp50_51_summary.py --exp 50 -> results/motornet/exp50/summary.json), then the set table.
#   sbatch --dependency=afterok:<exp50_measure job> jobs/exp50_summary_cpu.sbatch
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
export TMPDIR=${SCRATCH_DIR:-$PWD/scratch}/pytest_tmp
mkdir -p $TMPDIR
F="grep -v ^WARNING\|^I0000\|^E0000"
FAIL=0
echo "host=$(hostname) start=$(date)"
python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/exp50_summary tests/test_exp50_51_summary.py
rc=$?; echo "tests rc=$rc"; [ $rc = 0 ] || FAIL=1
python report/codol_ladder_checkpoints.py --set exp50 --stage cpu 2>&1 | $F
rc=${PIPESTATUS[0]}; echo "checkpoints rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
python report/exp50_51_summary.py --exp 50 2>&1 | $F
rc=${PIPESTATUS[0]}; echo "summary rc=$rc $(date)"; [ $rc = 0 ] || FAIL=1
python3 scripts/codol_set_table.py --cells codol-fs0.2-pgcritic,codol-fs0.2-a2c-lam1-lr1e-3-48e9,codol-fs0.2-pglin,codol-fs0.2-a2c-lam1-48e9
echo "FAIL=$FAIL end=$(date)"
exit $FAIL
