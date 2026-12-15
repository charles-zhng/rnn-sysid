#!/bin/bash
#SBATCH --job-name=exp54_tests
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH --partition=kempner_h100
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
# exp_54: tests of the train_pg flags and the existing train_pg tests, then a short benchmark of each train_pg rung
# at the pilot settings (2 seeds vmapped; writes nothing).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
export TMPDIR=${SCRATCH_DIR:-$PWD/scratch}/pytest_tmp; mkdir -p $TMPDIR
python -m pytest -q -p no:cacheprovider --basetemp=$TMPDIR/exp54 tests/test_exp54_train_pg_flags.py tests/test_train_pg.py tests/test_exp50_critic_baseline.py
echo "tests rc=$? $(date)"
for b in --linear-baseline --critic-baseline; do
  python $(sed -n 1p jobs/tasks_exp54_train.txt | sed 's/ --linear-baseline//') $b --bench 3 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
done
echo "end=$(date)"
