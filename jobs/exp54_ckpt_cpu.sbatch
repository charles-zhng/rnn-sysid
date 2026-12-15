#!/bin/bash
#SBATCH --job-name=exp54_ckpt_cpu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=test
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# exp_54 / Fig 6: signatures + positions (report/exp54_ckpt.py --stage cpu -> results/motornet/exp54/fig6_positions.json),
# then the figure (report/paper_figs/fig6_equal_settings.py).
cd .
source .venv/bin/activate
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
echo "host=$(hostname) start=$(date)"
python report/exp54_ckpt.py --stage cpu 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
rc=${PIPESTATUS[0]}; echo "cpu rc=$rc $(date)"
[ $rc = 0 ] || exit $rc
cd report/paper_figs && python fig6_equal_settings.py 2>&1 | grep -v "^WARNING\|^I0000\|^E0000"
rc=${PIPESTATUS[0]}; echo "fig rc=$rc end=$(date)"
exit $rc
