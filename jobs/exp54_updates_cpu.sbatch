#!/bin/bash
#SBATCH --job-name=exp54_updates_cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
# exp_54 / fig6_updates: positions of all four measures at every checkpoint (report/exp54_updates.py --stage cpu ->
# results/motornet/exp54/updates_positions.json), then the figure (report/paper_figs/fig6_updates.py).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
export TMPDIR=${SCRATCH_DIR:-$PWD/scratch}/tmp; mkdir -p $TMPDIR
echo "host=$(hostname) start=$(date)"
if [ "${SKIP_CPU:-0}" != 1 ]; then
  python report/exp54_updates.py --stage counts 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
  python report/exp54_updates.py --stage cpu 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
  rc=${PIPESTATUS[0]}; echo "cpu rc=$rc $(date)"
  [ $rc = 0 ] || exit $rc
fi
cd report/paper_figs && python fig6_updates.py 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
rc=${PIPESTATUS[0]}; echo "fig rc=$rc end=$(date)"
exit $rc
